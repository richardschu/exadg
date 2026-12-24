/*  ______________________________________________________________________
 *
 *  ExaDG - High-Order Discontinuous Galerkin for the Exa-Scale
 *
 *  Copyright (C) 2026 by the ExaDG authors
 *
 *  This program is free software: you can redistribute it and/or modify
 *  it under the terms of the GNU General Public License as published by
 *  the Free Software Foundation, either version 3 of the License, or
 *  (at your option) any later version.
 *
 *  This program is distributed in the hope that it will be useful,
 *  but WITHOUT ANY WARRANTY; without even the implied warranty of
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 *  GNU General Public License for more details.
 *
 *  You should have received a copy of the GNU General Public License
 *  along with this program. If not, see <https://www.gnu.org/licenses/>.
 *  ______________________________________________________________________
 */

// deal.II
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/fe_interface_values.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/solver_cg.h>
#include <deal.II/lac/solver_control.h>
#include <deal.II/lac/sparsity_tools.h>
#include <deal.II/numerics/vector_tools_mean_value.h>

// Trilinos
#if defined(DEAL_II_WITH_TRILINOS) && !defined(DEAL_II_TRILINOS_WITH_EPETRA)
DEAL_II_DISABLE_EXTRA_DIAGNOSTICS
#  include <TpetraExt_MatrixMatrix.hpp>
DEAL_II_ENABLE_EXTRA_DIAGNOSTICS
#endif

// ExaDG
#include <exadg/incompressible_navier_stokes/preconditioners/bfbt_preconditioner.h>

#ifdef DEAL_II_WITH_TRILINOS
namespace ExaDG
{
namespace IncNS
{
namespace
{
template<typename Number>
void
copy_to_trilinos(dealii::TrilinosWrappers::MPI::Vector &                    dst,
                 dealii::LinearAlgebra::distributed::Vector<Number> const & src)
{
  for(unsigned int i = 0; i < src.locally_owned_size(); ++i)
    dst[src.get_partitioner()->local_to_global(i)] = src.local_element(i);
  dst.compress(dealii::VectorOperation::insert);
}

template<typename Number>
void
copy_from_trilinos(dealii::LinearAlgebra::distributed::Vector<Number> & dst,
                   dealii::TrilinosWrappers::MPI::Vector const &        src)
{
  for(unsigned int i = 0; i < dst.locally_owned_size(); ++i)
    dst.local_element(i) = src[dst.get_partitioner()->local_to_global(i)];
}

// result = B^T diag(d) B. The Epetra matrices of deal.II provide this product as Tmmult(), the
// Tpetra matrices do not.
void
Tmmult_weighted(dealii::TrilinosWrappers::SparseMatrix &       result,
                dealii::TrilinosWrappers::SparseMatrix const & B,
                dealii::TrilinosWrappers::MPI::Vector const &  d)
{
#  ifdef DEAL_II_TRILINOS_WITH_EPETRA
  B.Tmmult(result, B, d);
#  else
  using TpetraMatrix =
    dealii::LinearAlgebra::TpetraWrappers::TpetraTypes::MatrixType<double,
                                                                   dealii::MemorySpace::Host>;

  TpetraMatrix const & B_tpetra = B.trilinos_matrix();

  TpetraMatrix d_B(B_tpetra, Teuchos::Copy);
  d_B.leftScale(d.trilinos_vector());

  TpetraMatrix product(B_tpetra.getDomainMap(), 0);
  Tpetra::MatrixMatrix::Multiply(B_tpetra, true, d_B, false, product);

  // copy the locally owned rows to the matrix of deal.II
  auto const & row_map = *product.getRowMap();
  auto const & col_map = *product.getColMap();

  auto const loop_rows = [&](auto const & process_row) {
    std::vector<dealii::types::global_dof_index> columns;
    for(unsigned int row = 0; row < row_map.getLocalNumElements(); ++row)
    {
      typename TpetraMatrix::local_inds_host_view_type indices;
      typename TpetraMatrix::values_host_view_type     values;
      product.getLocalRowView(row, indices, values);

      columns.resize(indices.extent(0));
      for(unsigned int i = 0; i < columns.size(); ++i)
        columns[i] = col_map.getGlobalElement(indices(i));

      process_row(row_map.getGlobalElement(row), columns, values);
    }
  };

  dealii::IndexSet const         owned = B.locally_owned_domain_indices();
  dealii::DynamicSparsityPattern sparsity(owned.size(), owned.size(), owned);
  loop_rows([&](auto const row, auto const & columns, auto const &) {
    sparsity.add_entries(row, columns.begin(), columns.end());
  });

  result.reinit(owned, owned, sparsity, B.get_mpi_communicator());
  loop_rows([&](auto const row, auto const & columns, auto const & values) {
    result.set(row, columns.size(), columns.data(), values.data());
  });
  result.compress(dealii::VectorOperation::insert);
#  endif
}
} // namespace

template<int dim, typename Number>
void
BFBTPreconditioner<dim, Number>::initialize(
  dealii::MatrixFree<dim, Number> const &              matrix_free_in,
  dealii::Mapping<dim> const &                         mapping_in,
  dealii::AffineConstraints<Number> const &            constraint_u_in,
  BFBTPreconditionerData<dim> const &                  data_in,
  MomentumOperator<dim, Number> const &                momentum_operator_in,
  DivergenceOperator<dim, Number> const &              divergence_operator_in,
  GradientOperator<dim, Number> const &                gradient_operator_in,
  std::vector<dealii::types::global_dof_index> const & identity_rows_in)
{
  matrix_free         = &matrix_free_in;
  mapping             = &mapping_in;
  constraint_u        = &constraint_u_in;
  data                = data_in;
  momentum_operator   = &momentum_operator_in;
  divergence_operator = &divergence_operator_in;
  gradient_operator   = &gradient_operator_in;
  identity_rows       = &identity_rows_in;

  matrix_free->initialize_dof_vector(inverse_diagonal, data.divergence_data.dof_index_velocity);
  matrix_free->initialize_dof_vector(velocity_1, data.divergence_data.dof_index_velocity);
  matrix_free->initialize_dof_vector(velocity_2, data.divergence_data.dof_index_velocity);
  matrix_free->initialize_dof_vector(pressure_1, data.divergence_data.dof_index_pressure);

  auto const & dof_handler_p =
    matrix_free->get_dof_handler(data.divergence_data.dof_index_pressure);
  trilinos_src.reinit(dof_handler_p.locally_owned_dofs(), dof_handler_p.get_mpi_communicator());
  trilinos_dst.reinit(trilinos_src);

  assemble_divergence_matrix_transpose();

  this->update_needed = true;
}

template<int dim, typename Number>
void
BFBTPreconditioner<dim, Number>::assemble_divergence_matrix_transpose()
{
  auto const & dof_handler_u =
    matrix_free->get_dof_handler(data.divergence_data.dof_index_velocity);
  auto const & dof_handler_p =
    matrix_free->get_dof_handler(data.divergence_data.dof_index_pressure);
  auto const &   fe_collection_u = dof_handler_u.get_fe_collection();
  auto const &   fe_collection_p = dof_handler_p.get_fe_collection();
  auto const &   fe_u            = fe_collection_u[0];
  auto const &   fe_p            = fe_collection_p[0];
  bool const     is_mixed        = fe_collection_u.size() > 1;
  MPI_Comm const comm            = dof_handler_u.get_mpi_communicator();

  AssertThrow(fe_p.conforms(dealii::FiniteElementData<dim>::L2) and fe_p.n_dofs_per_face() == 0,
              dealii::ExcMessage("BFBT requires a discontinuous pressure space."));

  dealii::Quadrature<dim - 1> const & face_quadrature =
    matrix_free->get_face_quadrature(data.divergence_data.quad_index);

  // one object per type of cell
  std::vector<std::unique_ptr<dealii::FEValues<dim>>> fe_values_u_collection;
  std::vector<std::unique_ptr<dealii::FEValues<dim>>> fe_values_p_collection;
  for(unsigned int i = 0; i < fe_collection_u.size(); ++i)
  {
    dealii::Quadrature<dim> const & cell_quadrature =
      matrix_free->get_quadrature(data.divergence_data.quad_index, i);
    fe_values_u_collection.push_back(
      std::make_unique<dealii::FEValues<dim>>(*mapping,
                                              fe_collection_u[i],
                                              cell_quadrature,
                                              dealii::update_values | dealii::update_gradients |
                                                dealii::update_JxW_values));
    fe_values_p_collection.push_back(
      std::make_unique<dealii::FEValues<dim>>(*mapping,
                                              fe_collection_p[i],
                                              cell_quadrature,
                                              dealii::update_values | dealii::update_gradients));
  }

  // On mixed meshes, the two cells of a face might have different finite
  // elements, which are evaluated separately.
  std::vector<std::unique_ptr<dealii::FEFaceValues<dim>>> fe_face_u_m, fe_face_u_p, fe_face_p_m;
  if(is_mixed)
  {
    for(unsigned int i = 0; i < fe_collection_u.size(); ++i)
    {
      auto const reference_cell = fe_collection_u[i].reference_cell();

      dealii::hp::QCollection<dim - 1> face_quadratures;
      for(unsigned int const f : reference_cell.face_indices())
        face_quadratures.push_back(
          reference_cell.face_reference_cell(f).get_gauss_type_quadrature(fe_u.degree + 1));
      if(reference_cell.is_hyper_cube() or reference_cell.is_simplex())
        face_quadratures = dealii::hp::QCollection<dim - 1>(face_quadratures[0]);

      fe_face_u_m.push_back(std::make_unique<dealii::FEFaceValues<dim>>(
        *mapping,
        fe_collection_u[i],
        face_quadratures,
        dealii::update_values | dealii::update_JxW_values | dealii::update_normal_vectors));
      fe_face_u_p.push_back(std::make_unique<dealii::FEFaceValues<dim>>(
        *mapping, fe_collection_u[i], face_quadratures, dealii::update_values));
      fe_face_p_m.push_back(std::make_unique<dealii::FEFaceValues<dim>>(
        *mapping, fe_collection_p[i], face_quadratures, dealii::update_values));
    }
  }

  dealii::FEInterfaceValues<dim> fe_interface_u(*mapping,
                                                fe_u,
                                                face_quadrature,
                                                dealii::update_values | dealii::update_JxW_values |
                                                  dealii::update_normal_vectors);
  dealii::FEFaceValues<dim>      fe_face_p(*mapping, fe_p, face_quadrature, dealii::update_values);
  dealii::FESubfaceValues<dim> fe_subface_p(*mapping, fe_p, face_quadrature, dealii::update_values);

  std::vector<dealii::types::global_dof_index> dof_indices_u, dof_indices_p;

  dealii::IndexSet const relevant_u =
    dealii::DoFTools::extract_locally_relevant_dofs(dof_handler_u);
  dealii::DynamicSparsityPattern sparsity(dof_handler_u.n_dofs(),
                                          dof_handler_p.n_dofs(),
                                          relevant_u);

  // Each locally owned cell K contributes the rows of the pressure test
  // functions of K, i.e., the columns of K in B^T, from its cell integral and
  // from the face integrals of all faces of K, evaluated from the side of K.
  // The weak form matches DivergenceOperator with the homogeneous boundary
  // conditions.
  bool const cell_weak =
    data.divergence_data.integration_by_parts and
    data.divergence_data.formulation == FormulationVelocityDivergenceTerm::Weak;

  // the mapping only knows the type of the cell on mixed meshes
  auto const reinit = [&](auto & fe_values, auto const & cell, auto const &... face) {
    if(is_mixed)
      fe_values.reinit(typename dealii::Triangulation<dim>::cell_iterator(cell), face...);
    else
      fe_values.reinit(cell, face...);
  };

  auto const loop = [&](bool const assemble) {
    dealii::FullMatrix<double> local_matrix;
    for(auto const & cell_u : dof_handler_u.active_cell_iterators())
    {
      if(not cell_u->is_locally_owned())
        continue;

      typename dealii::DoFHandler<dim>::active_cell_iterator const cell_p(
        &dof_handler_p.get_triangulation(), cell_u->level(), cell_u->index(), &dof_handler_p);

      unsigned int const fe_index = is_mixed ? cell_u->active_fe_index() : 0;
      unsigned int const n_dofs_u = fe_collection_u[fe_index].n_dofs_per_cell();
      unsigned int const n_dofs_p = fe_collection_p[fe_index].n_dofs_per_cell();

      dof_indices_p.resize(n_dofs_p);
      cell_p->get_dof_indices(dof_indices_p);

      // cell integral
      dof_indices_u.resize(n_dofs_u);
      cell_u->get_dof_indices(dof_indices_u);
      local_matrix.reinit(n_dofs_u, n_dofs_p);
      if(assemble)
      {
        dealii::FEValues<dim> & fe_values_u = *fe_values_u_collection[fe_index];
        dealii::FEValues<dim> & fe_values_p = *fe_values_p_collection[fe_index];
        reinit(fe_values_u, cell_u);
        reinit(fe_values_p, cell_p);
        for(unsigned int const q : fe_values_u.quadrature_point_indices())
          for(unsigned int i = 0; i < n_dofs_u; ++i)
          {
            dealii::Tensor<1, dim> u;
            double                 div_u = 0.0;
            for(unsigned int d = 0; d < dim; ++d)
            {
              u[d] = fe_values_u.shape_value_component(i, q, d);
              div_u += fe_values_u.shape_grad_component(i, q, d)[d];
            }
            for(unsigned int j = 0; j < n_dofs_p; ++j)
            {
              double const value = cell_weak ? -(u * fe_values_p.shape_grad(j, q)) :
                                               div_u * fe_values_p.shape_value(j, q);
              local_matrix(i, j) += value * fe_values_u.JxW(q);
            }
          }
      }
      constraint_u->distribute_local_to_global(local_matrix,
                                               dof_indices_u,
                                               dealii::AffineConstraints<Number>(),
                                               dof_indices_p,
                                               divergence_matrix_transpose);
      if(not assemble)
        constraint_u->add_entries_local_to_global(dof_indices_u,
                                                  dealii::AffineConstraints<Number>(),
                                                  dof_indices_p,
                                                  sparsity);

      // face integrals
      if(not data.divergence_data.integration_by_parts)
        continue;

      for(unsigned int const f : cell_u->face_indices())
      {
        bool const at_boundary = cell_u->at_boundary(f) and not cell_u->has_periodic_neighbor(f);

        BoundaryTypeU boundary_type = BoundaryTypeU::Undefined;
        if(at_boundary)
        {
          boundary_type =
            data.divergence_data.bc->get_boundary_type(cell_u->face(f)->boundary_id());
          // homogeneous exterior value: -u (Dirichlet), u (Neumann), u with
          // the normal component reversed (symmetry)
          bool const zero_flux = data.divergence_data.use_boundary_data and
                                 (boundary_type == BoundaryTypeU::Dirichlet or
                                  boundary_type == BoundaryTypeU::DirichletCached or
                                  boundary_type == BoundaryTypeU::Symmetry);
          if(data.divergence_data.formulation == FormulationVelocityDivergenceTerm::Weak and
             zero_flux)
            continue;
          if(data.divergence_data.formulation == FormulationVelocityDivergenceTerm::Strong and
             (not data.divergence_data.use_boundary_data or
              boundary_type == BoundaryTypeU::Neumann))
            continue;
        }

        // The function shape_value_u(is_interior, i, q, d) returns the values of
        // the velocity shape functions, `fe_face_values_u` normals and weights.
        auto const assemble_facet =
          [&](std::vector<dealii::types::global_dof_index> const & interface_dofs,
              auto const &                                         shape_value_u,
              auto const &                                         fe_face_values_u,
              dealii::FEFaceValuesBase<dim> const &                fe_face_values_p) {
            unsigned int const n_interface_dofs = interface_dofs.size();
            local_matrix.reinit(n_interface_dofs, n_dofs_p);

            if(assemble)
            {
              for(unsigned int const q : fe_face_values_p.quadrature_point_indices())
              {
                dealii::Tensor<1, dim> const normal = fe_face_values_u.normal_vector(q);
                for(unsigned int i = 0; i < n_interface_dofs; ++i)
                {
                  dealii::Tensor<1, dim> u_m, u_p;
                  for(unsigned int d = 0; d < dim; ++d)
                  {
                    u_m[d] = shape_value_u(true, i, q, d);
                    if(not at_boundary)
                      u_p[d] = shape_value_u(false, i, q, d);
                  }
                  if(at_boundary)
                  {
                    if(not data.divergence_data.use_boundary_data or
                       boundary_type == BoundaryTypeU::Neumann)
                      u_p = u_m;
                    else if(boundary_type == BoundaryTypeU::Symmetry)
                      u_p = u_m - 2.0 * (u_m * normal) * normal;
                    else
                      u_p = -u_m;
                  }

                  dealii::Tensor<1, dim> const flux = 0.5 * (u_m + u_p);
                  double const                 flux_normal =
                    (data.divergence_data.formulation == FormulationVelocityDivergenceTerm::Weak) ?
                                      flux * normal :
                                      (flux - u_m) * normal;
                  for(unsigned int j = 0; j < n_dofs_p; ++j)
                    local_matrix(i, j) +=
                      flux_normal * fe_face_values_p.shape_value(j, q) * fe_face_values_u.JxW(q);
                }
              }
            }
            constraint_u->distribute_local_to_global(local_matrix,
                                                     interface_dofs,
                                                     dealii::AffineConstraints<Number>(),
                                                     dof_indices_p,
                                                     divergence_matrix_transpose);
            if(not assemble)
              constraint_u->add_entries_local_to_global(interface_dofs,
                                                        dealii::AffineConstraints<Number>(),
                                                        dof_indices_p,
                                                        sparsity);
          };

        auto const assemble_single_facet =
          [&](dealii::FEFaceValuesBase<dim> const & fe_face_values_p) {
            assemble_facet(
              fe_interface_u.get_interface_dof_indices(),
              [&](bool const         is_interior,
                  unsigned int const i,
                  unsigned int const q,
                  unsigned int const d) {
                return fe_interface_u.shape_value(is_interior, i, q, d);
              },
              fe_interface_u,
              fe_face_values_p);
          };

        if(is_mixed)
        {
          dealii::FEFaceValues<dim> & fe_u_m = *fe_face_u_m[fe_index];
          reinit(fe_u_m, cell_u, f);
          reinit(*fe_face_p_m[fe_index], cell_p, f);

          std::vector<dealii::types::global_dof_index> interface_dofs = dof_indices_u;

          dealii::FEFaceValues<dim> * fe_u_p = nullptr;
          if(not at_boundary)
          {
            bool const is_periodic = cell_u->has_periodic_neighbor(f);
            auto const neighbor    = cell_u->neighbor_or_periodic_neighbor(f);
            AssertThrow(neighbor->is_active() and neighbor->level() == cell_u->level(),
                        dealii::ExcMessage("BFBT does not support hanging nodes on mixed meshes."));

            fe_u_p = fe_face_u_p[neighbor->active_fe_index()].get();
            reinit(*fe_u_p,
                   neighbor,
                   is_periodic ? cell_u->periodic_neighbor_face_no(f) :
                                 cell_u->neighbor_of_neighbor(f));

            std::vector<dealii::types::global_dof_index> neighbor_dofs(
              neighbor->get_fe().n_dofs_per_cell());
            neighbor->get_dof_indices(neighbor_dofs);
            interface_dofs.insert(interface_dofs.end(), neighbor_dofs.begin(), neighbor_dofs.end());
          }

          assemble_facet(
            interface_dofs,
            [&](bool const         is_interior,
                unsigned int const i,
                unsigned int const q,
                unsigned int const d) {
              if(is_interior)
                return i < n_dofs_u ? fe_u_m.shape_value_component(i, q, d) : 0.0;
              else
                return i < n_dofs_u ? 0.0 : fe_u_p->shape_value_component(i - n_dofs_u, q, d);
            },
            fe_u_m,
            *fe_face_p_m[fe_index]);
        }
        else if(at_boundary)
        {
          fe_interface_u.reinit(cell_u, f, dealii::numbers::invalid_unsigned_int);
          fe_face_p.reinit(cell_p, f);
          assemble_single_facet(fe_face_p);
        }
        else
        {
          bool const is_periodic = cell_u->has_periodic_neighbor(f);
          auto const neighbor    = cell_u->neighbor_or_periodic_neighbor(f);

          if(neighbor->has_children())
          {
            unsigned int const nf =
              is_periodic ? cell_u->periodic_neighbor_face_no(f) : cell_u->neighbor_of_neighbor(f);
            unsigned int const n_subfaces =
              is_periodic ? neighbor->face(nf)->n_children() : cell_u->face(f)->n_children();

            for(unsigned int subface_no = 0; subface_no < n_subfaces; ++subface_no)
            {
              auto const neighbor_child =
                is_periodic ? cell_u->periodic_neighbor_child_on_subface(f, subface_no) :
                              cell_u->neighbor_child_on_subface(f, subface_no);
              AssertThrow(neighbor_child->is_active(),
                          dealii::ExcMessage(
                            "BFBT expects 2:1 face-balanced meshes across hanging subfaces."));
              fe_interface_u.reinit(
                cell_u, f, subface_no, neighbor_child, nf, dealii::numbers::invalid_unsigned_int);
              fe_subface_p.reinit(cell_p, f, subface_no);
              assemble_single_facet(fe_subface_p);
            }
          }
          else
          {
            bool const neighbor_is_coarser = is_periodic ? cell_u->periodic_neighbor_is_coarser(f) :
                                                           cell_u->neighbor_is_coarser(f);
            unsigned int nf                = dealii::numbers::invalid_unsigned_int;
            unsigned int neighbor_subface  = dealii::numbers::invalid_unsigned_int;
            if(neighbor_is_coarser)
            {
              auto const nf_sub = is_periodic ?
                                    cell_u->periodic_neighbor_of_coarser_periodic_neighbor(f) :
                                    cell_u->neighbor_of_coarser_neighbor(f);
              nf                = nf_sub.first;
              neighbor_subface  = nf_sub.second;
            }
            else
            {
              nf = is_periodic ? cell_u->periodic_neighbor_face_no(f) :
                                 cell_u->neighbor_of_neighbor(f);
            }

            fe_interface_u.reinit(
              cell_u, f, dealii::numbers::invalid_unsigned_int, neighbor, nf, neighbor_subface);
            fe_face_p.reinit(cell_p, f);
            assemble_single_facet(fe_face_p);
          }
        }
      }
    }
  };

  loop(false);
  dealii::SparsityTools::distribute_sparsity_pattern(sparsity,
                                                     dof_handler_u.locally_owned_dofs(),
                                                     comm,
                                                     relevant_u);
  divergence_matrix_transpose.reinit(dof_handler_u.locally_owned_dofs(),
                                     dof_handler_p.locally_owned_dofs(),
                                     sparsity,
                                     comm);
  loop(true);
  divergence_matrix_transpose.compress(dealii::VectorOperation::add);
}

template<int dim, typename Number>
void
BFBTPreconditioner<dim, Number>::update()
{
  // C^{-1} = diag(A)^{-1}, without the rows with strongly imposed values
  momentum_operator->calculate_inverse_diagonal(inverse_diagonal);
  for(auto const row : *identity_rows)
    inverse_diagonal(row) = 0.0;

  dealii::TrilinosWrappers::MPI::Vector inverse_diagonal_trilinos(
    matrix_free->get_dof_handler(data.divergence_data.dof_index_velocity).locally_owned_dofs(),
    matrix_free->get_dof_handler(data.divergence_data.dof_index_velocity).get_mpi_communicator());
  copy_to_trilinos(inverse_diagonal_trilinos, inverse_diagonal);

  // B C^{-1} B^T = (B^T)^T C^{-1} B^T
  Tmmult_weighted(schur_matrix, divergence_matrix_transpose, inverse_diagonal_trilinos);

  dealii::TrilinosWrappers::PreconditionAMG::AdditionalData amg_data;
  amg_data.elliptic = true;
#  ifdef DEAL_II_TRILINOS_WITH_EPETRA
  amg_data.higher_order_elements = true;
#  endif
  amg_data.smoother_sweeps       = 2;
  amg_data.aggregation_threshold = 1e-4;
  amg.initialize(schur_matrix, amg_data);

  this->update_needed = false;
}

template<int dim, typename Number>
unsigned int
BFBTPreconditioner<dim, Number>::solve_inner(VectorType & dst, VectorType const & src) const
{
  copy_to_trilinos(trilinos_src, src);
  trilinos_dst = 0.0;

  // relative tolerance only: an absolute tolerance would stop the inner solves
  // once the outer residual is small and degrade the preconditioner
  dealii::ReductionControl control(data.solver_data.max_iter, 0.0, data.solver_data.rel_tol);
  dealii::SolverCG<dealii::TrilinosWrappers::MPI::Vector> solver(control);
  solver.solve(schur_matrix, trilinos_dst, trilinos_src, amg);

  copy_from_trilinos(dst, trilinos_dst);

  ++n_inner_solves;
  n_inner_iterations += control.last_step();

  return control.last_step();
}

template<int dim, typename Number>
void
BFBTPreconditioner<dim, Number>::vmult(VectorType & dst, VectorType const & src) const
{
  // y = (B C^{-1} B^T)^{-1} src
  pressure_1 = src;
  if(data.operator_is_singular)
    dealii::VectorTools::subtract_mean_value(pressure_1);
  solve_inner(dst, pressure_1);

  // B C^{-1} A C^{-1} B^T y with B^T = gradient operator, B = -divergence
  // operator
  gradient_operator->apply(velocity_1, dst);
  velocity_1.scale(inverse_diagonal);
  momentum_operator->vmult(velocity_2, velocity_1);
  velocity_2.scale(inverse_diagonal);
  divergence_operator->apply(pressure_1, velocity_2);
  pressure_1 *= -1.0;

  // (B C^{-1} B^T)^{-1}
  if(data.operator_is_singular)
    dealii::VectorTools::subtract_mean_value(pressure_1);
  solve_inner(dst, pressure_1);
}

template<int dim, typename Number>
double
BFBTPreconditioner<dim, Number>::get_average_inner_iterations() const
{
  return n_inner_solves > 0 ? double(n_inner_iterations) / double(n_inner_solves) : 0.0;
}

template class BFBTPreconditioner<2, double>;
template class BFBTPreconditioner<3, double>;

} // namespace IncNS
} // namespace ExaDG
#endif
