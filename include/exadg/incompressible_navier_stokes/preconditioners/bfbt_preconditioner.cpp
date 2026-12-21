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
#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/solver_cg.h>
#include <deal.II/lac/solver_control.h>
#include <deal.II/lac/trilinos_sparsity_pattern.h>
#include <deal.II/numerics/vector_tools_mean_value.h>

// ExaDG
#include <exadg/incompressible_navier_stokes/preconditioners/bfbt_preconditioner.h>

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
  auto const &   fe_u = dof_handler_u.get_fe();
  auto const &   fe_p = dof_handler_p.get_fe();
  MPI_Comm const comm = dof_handler_u.get_mpi_communicator();

  AssertThrow(fe_p.conforms(dealii::FiniteElementData<dim>::L2) and fe_p.n_dofs_per_face() == 0,
              dealii::ExcMessage("BFBT requires a discontinuous pressure space."));

  dealii::Quadrature<dim> const & quadrature =
    matrix_free->get_quadrature(data.divergence_data.quad_index);
  dealii::Quadrature<dim - 1> const & face_quadrature =
    matrix_free->get_face_quadrature(data.divergence_data.quad_index);

  dealii::FEValues<dim>          fe_values_u(*mapping,
                                    fe_u,
                                    quadrature,
                                    dealii::update_values | dealii::update_gradients |
                                      dealii::update_JxW_values);
  dealii::FEValues<dim>          fe_values_p(*mapping,
                                    fe_p,
                                    quadrature,
                                    dealii::update_values | dealii::update_gradients);
  dealii::FEInterfaceValues<dim> fe_interface_u(*mapping,
                                                fe_u,
                                                face_quadrature,
                                                dealii::update_values | dealii::update_JxW_values |
                                                  dealii::update_normal_vectors);
  dealii::FEFaceValues<dim>      fe_face_p(*mapping, fe_p, face_quadrature, dealii::update_values);
  dealii::FESubfaceValues<dim>   fe_subface_p(*mapping,
                                            fe_p,
                                            face_quadrature,
                                            dealii::update_values);

  unsigned int const n_dofs_u = fe_u.n_dofs_per_cell();
  unsigned int const n_dofs_p = fe_p.n_dofs_per_cell();

  std::vector<dealii::types::global_dof_index> dof_indices_u(n_dofs_u), dof_indices_p(n_dofs_p);

  dealii::IndexSet const relevant_u =
    dealii::DoFTools::extract_locally_relevant_dofs(dof_handler_u);
  dealii::TrilinosWrappers::SparsityPattern sparsity(
    dof_handler_u.locally_owned_dofs(), dof_handler_p.locally_owned_dofs(), relevant_u, comm, 0);

  // Each locally owned cell K contributes the rows of the pressure test
  // functions of K, i.e., the columns of K in B^T, from its cell integral and
  // from the face integrals of all faces of K, evaluated from the side of K.
  // The weak form matches DivergenceOperator with the homogeneous boundary
  // conditions.
  bool const cell_weak =
    data.divergence_data.integration_by_parts and
    data.divergence_data.formulation == FormulationVelocityDivergenceTerm::Weak;

  auto const loop = [&](bool const assemble) {
    dealii::FullMatrix<double> local_matrix;
    for(auto const & cell_u : dof_handler_u.active_cell_iterators())
    {
      if(not cell_u->is_locally_owned())
        continue;

      typename dealii::DoFHandler<dim>::active_cell_iterator const cell_p(
        &dof_handler_p.get_triangulation(), cell_u->level(), cell_u->index(), &dof_handler_p);
      cell_p->get_dof_indices(dof_indices_p);

      // cell integral
      cell_u->get_dof_indices(dof_indices_u);
      local_matrix.reinit(n_dofs_u, n_dofs_p);
      if(assemble)
      {
        fe_values_u.reinit(cell_u);
        fe_values_p.reinit(cell_p);
        for(unsigned int q = 0; q < quadrature.size(); ++q)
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

        auto const assemble_single_facet =
          [&](dealii::FEFaceValuesBase<dim> const & fe_face_values_p) {
            std::vector<dealii::types::global_dof_index> const interface_dofs =
              fe_interface_u.get_interface_dof_indices();
            unsigned int const n_interface_dofs = interface_dofs.size();
            local_matrix.reinit(n_interface_dofs, n_dofs_p);

            if(assemble)
            {
              for(unsigned int q = 0; q < face_quadrature.size(); ++q)
              {
                dealii::Tensor<1, dim> const normal = fe_interface_u.normal_vector(q);
                for(unsigned int i = 0; i < n_interface_dofs; ++i)
                {
                  dealii::Tensor<1, dim> u_m, u_p;
                  for(unsigned int d = 0; d < dim; ++d)
                  {
                    u_m[d] = fe_interface_u.shape_value(true, i, q, d);
                    if(not at_boundary)
                      u_p[d] = fe_interface_u.shape_value(false, i, q, d);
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
                      flux_normal * fe_face_values_p.shape_value(j, q) * fe_interface_u.JxW(q);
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

        if(at_boundary)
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
              fe_interface_u.reinit(cell_u,
                                    f,
                                    subface_no,
                                    neighbor_child,
                                    nf,
                                    dealii::numbers::invalid_unsigned_int);
              fe_subface_p.reinit(cell_p, f, subface_no);
              assemble_single_facet(fe_subface_p);
            }
          }
          else
          {
            bool const neighbor_is_coarser =
              is_periodic ? cell_u->periodic_neighbor_is_coarser(f) :
                            cell_u->neighbor_is_coarser(f);
            unsigned int nf               = dealii::numbers::invalid_unsigned_int;
            unsigned int neighbor_subface = dealii::numbers::invalid_unsigned_int;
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
  sparsity.compress();
  divergence_matrix_transpose.reinit(sparsity);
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
  divergence_matrix_transpose.Tmmult(schur_matrix,
                                     divergence_matrix_transpose,
                                     inverse_diagonal_trilinos);

  dealii::TrilinosWrappers::PreconditionAMG::AdditionalData amg_data;
  amg_data.elliptic              = true;
  amg_data.higher_order_elements = true;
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
