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

// C/C++
#include <algorithm>
#include <utility>
#include <vector>

// deal.II
#include <deal.II/lac/sparse_matrix_tools.h>

// ExaDG
#include <exadg/incompressible_navier_stokes/spatial_discretization/operators/augmented_momentum_operator.h>

namespace ExaDG
{
namespace IncNS
{
template<int dim, typename Number>
AugmentedMomentumOperator<dim, Number>::AugmentedMomentumOperator()
#ifdef DEAL_II_WITH_TRILINOS
  : augmented_matrix_initialized(false)
#endif
{
}

template<int dim, typename Number>
void
AugmentedMomentumOperator<dim, Number>::initialize(
  dealii::MatrixFree<dim, Number> const &    matrix_free,
  dealii::AffineConstraints<Number> const &  affine_constraints,
  MomentumOperatorData<dim> const &          momentum_data,
  AugmentedMomentumOperatorData<dim> const & augmentation_data_in,
  dealii::Mapping<dim> const &               mapping)
{
  Base::initialize(matrix_free, affine_constraints, momentum_data, mapping);

  AssertThrow(
    this->is_dg,
    dealii::ExcMessage(
      "AugmentedMomentumOperator is only implemented for discontinuous velocity spaces."));
  AssertThrow(
    this->get_level() == dealii::numbers::invalid_unsigned_int,
    dealii::ExcMessage(
      "AugmentedMomentumOperator is only implemented on active meshes (pure p-multigrid)."));

  augmentation_data = augmentation_data_in;

  dealii::FiniteElement<dim> const & fe_p =
    matrix_free.get_dof_handler(augmentation_data.dof_index_pressure).get_fe();
  AssertThrow(fe_p.conforms(dealii::FiniteElementData<dim>::L2),
              dealii::ExcMessage(
                "AugmentedMomentumOperator requires a discontinuous pressure space."));
  AssertThrow(
    not matrix_free.get_dof_handler(this->get_dof_index()).get_triangulation().has_hanging_nodes(),
    dealii::ExcMessage("AugmentedMomentumOperator does not support meshes with hanging nodes."));

  DivergenceOperatorData<dim> div_data = augmentation_data.divergence_data;
  div_data.dof_index_velocity          = this->get_dof_index();
  div_data.dof_index_pressure          = augmentation_data.dof_index_pressure;
  div_data.quad_index                  = augmentation_data.quad_index_velocity;
  divergence_operator.initialize(matrix_free, div_data);

  GradientOperatorData<dim> grad_data = augmentation_data.gradient_data;
  grad_data.dof_index_velocity        = this->get_dof_index();
  grad_data.dof_index_pressure        = augmentation_data.dof_index_pressure;
  grad_data.quad_index                = augmentation_data.quad_index_velocity;
  gradient_operator.initialize(matrix_free, grad_data);

  InverseMassOperatorData<Number> inv_mass_data;
  inv_mass_data.dof_index  = augmentation_data.dof_index_pressure;
  inv_mass_data.quad_index = augmentation_data.quad_index_pressure;
  inv_mass_data.parameters = augmentation_data.inverse_mass_parameters;
  inverse_mass_pressure.initialize(matrix_free, inv_mass_data);

  matrix_free.initialize_dof_vector(tmp_pressure, augmentation_data.dof_index_pressure);
  matrix_free.initialize_dof_vector(tmp_pressure_2, augmentation_data.dof_index_pressure);
  this->initialize_dof_vector(tmp_velocity);

#ifdef DEAL_II_WITH_TRILINOS
  augmented_matrix_initialized = false;
  ensure_augmented_matrix_initialized();
#endif
}

template<int dim, typename Number>
void
AugmentedMomentumOperator<dim, Number>::update_after_grid_motion()
{
  Base::update_after_grid_motion();
  inverse_mass_pressure.update();
#ifdef DEAL_II_WITH_TRILINOS
  augmented_matrix_initialized = false;
#endif
}

template<int dim, typename Number>
void
AugmentedMomentumOperator<dim, Number>::add_augmentation(VectorType &       dst,
                                                         VectorType const & src) const
{
  if(augmentation_data.gamma == 0.0)
    return;

  // B = -D (D = divergence_operator), and the homogeneous gradient_operator is
  // B^T = -D^T, so +gamma B^T M_p^{-1} B src = -gamma G_hom M_p^{-1} D src.
  divergence_operator.apply(tmp_pressure, src);
  inverse_mass_pressure.apply(tmp_pressure_2, tmp_pressure);
  gradient_operator.apply(tmp_velocity, tmp_pressure_2);
  dst.add(Number(-augmentation_data.gamma), tmp_velocity);
}

template<int dim, typename Number>
void
AugmentedMomentumOperator<dim, Number>::apply(VectorType & dst, VectorType const & src) const
{
  Base::apply(dst, src);
  add_augmentation(dst, src);
}

template<int dim, typename Number>
void
AugmentedMomentumOperator<dim, Number>::apply_add(VectorType & dst, VectorType const & src) const
{
  Base::apply_add(dst, src);
  add_augmentation(dst, src);
}

template<int dim, typename Number>
void
AugmentedMomentumOperator<dim, Number>::apply_before_after(
  VectorType &                                                        dst,
  VectorType const &                                                  src,
  std::function<void(const unsigned int, const unsigned int)> const & before,
  std::function<void(const unsigned int, const unsigned int)> const & after) const
{
  unsigned int const n_local =
    this->get_matrix_free().get_vector_partitioner(this->get_dof_index())->locally_owned_size();
  if(n_local > 0)
    before(0, n_local);

  this->apply(dst, src);

  if(n_local > 0)
    after(0, n_local);
}

template<int dim, typename Number>
void
AugmentedMomentumOperator<dim, Number>::add_diagonal(VectorType &) const
{
  AssertThrow(false,
              dealii::ExcMessage("Diagonal is not implemented for AugmentedMomentumOperator."));
}

template<int dim, typename Number>
void
AugmentedMomentumOperator<dim, Number>::initialize_block_diagonal_preconditioner(bool const) const
{
  AssertThrow(false,
              dealii::ExcMessage(
                "Block-diagonal preconditioner is not implemented for AugmentedMomentumOperator."));
}

template<int dim, typename Number>
void
AugmentedMomentumOperator<dim, Number>::update_block_diagonal_preconditioner() const
{
  AssertThrow(false,
              dealii::ExcMessage(
                "Block-diagonal preconditioner is not implemented for AugmentedMomentumOperator."));
}

template<int dim, typename Number>
void
AugmentedMomentumOperator<dim, Number>::apply_inverse_block_diagonal(VectorType &,
                                                                     VectorType const &) const
{
  AssertThrow(false,
              dealii::ExcMessage(
                "Block-diagonal preconditioner is not implemented for AugmentedMomentumOperator."));
}

template<int dim, typename Number>
void
AugmentedMomentumOperator<dim, Number>::apply_patch_operator(
  BlockVectorType &,
  BlockVectorType const &,
  Schwarz::PatchLayout<dim, Number> const &) const
{
  AssertThrow(false,
              dealii::ExcMessage(
                "Matrix-free patch operator is not implemented for AugmentedMomentumOperator; use "
                "VertexPatchSolver::Direct."));
}

template<int dim, typename Number>
void
AugmentedMomentumOperator<dim, Number>::compute_cell_quadratic_forms(
  unsigned int const,
  std::vector<LocalVector> const &,
  LocalVector &) const
{
  AssertThrow(false,
              dealii::ExcMessage(
                "Quadratic forms are not implemented for AugmentedMomentumOperator."));
}

template<int dim, typename Number>
void
AugmentedMomentumOperator<dim, Number>::compute_inner_face_quadratic_forms(
  unsigned int const,
  std::vector<LocalVector> const &,
  std::vector<LocalVector> const &,
  LocalVector &) const
{
  AssertThrow(false,
              dealii::ExcMessage(
                "Quadratic forms are not implemented for AugmentedMomentumOperator."));
}

template<int dim, typename Number>
void
AugmentedMomentumOperator<dim, Number>::compute_boundary_face_quadratic_forms(
  unsigned int const,
  std::vector<LocalVector> const &,
  LocalVector &) const
{
  AssertThrow(false,
              dealii::ExcMessage(
                "Quadratic forms are not implemented for AugmentedMomentumOperator."));
}

template<int dim, typename Number>
void
AugmentedMomentumOperator<dim, Number>::add_additional_sparsity(
  dealii::DynamicSparsityPattern & dsp) const
{
  dealii::DoFHandler<dim> const & dof_handler_u =
    this->get_matrix_free().get_dof_handler(this->get_dof_index());
  unsigned int const dofs_per_cell_u = dof_handler_u.get_fe().n_dofs_per_cell();

  std::vector<dealii::types::global_dof_index> cell_dofs(dofs_per_cell_u);
  std::vector<dealii::types::global_dof_index> clique_dofs;

  for(auto const & cell : dof_handler_u.active_cell_iterators())
  {
    if(not cell->is_locally_owned())
      continue;

    clique_dofs.clear();
    cell->get_dof_indices(cell_dofs);
    clique_dofs.insert(clique_dofs.end(), cell_dofs.begin(), cell_dofs.end());

    for(unsigned int const f : cell->face_indices())
    {
      if(not cell->at_boundary(f))
      {
        auto const neighbor = cell->neighbor(f);
        Assert(not neighbor->has_children(), dealii::ExcNotImplemented());
        neighbor->get_dof_indices(cell_dofs);
        clique_dofs.insert(clique_dofs.end(), cell_dofs.begin(), cell_dofs.end());
      }
    }

    std::sort(clique_dofs.begin(), clique_dofs.end());
    clique_dofs.erase(std::unique(clique_dofs.begin(), clique_dofs.end()), clique_dofs.end());

    for(auto const row : clique_dofs)
      dsp.add_entries(row, clique_dofs.begin(), clique_dofs.end());
  }
}

#ifdef DEAL_II_WITH_TRILINOS
template<int dim, typename Number>
void
AugmentedMomentumOperator<dim, Number>::ensure_augmented_matrix_initialized() const
{
  if(augmented_matrix_initialized)
    return;

  dealii::MatrixFree<dim, Number> const & matrix_free = this->get_matrix_free();
  unsigned int const                      dof_index_u = this->get_dof_index();
  unsigned int const                      dof_index_p = augmentation_data.dof_index_pressure;
  unsigned int const                      quad_div    = augmentation_data.quad_index_velocity;
  unsigned int const                      quad_p      = augmentation_data.quad_index_pressure;

  MPI_Comm const mpi_comm = matrix_free.get_dof_handler(dof_index_u).get_mpi_communicator();

  this->internal_init_system_matrix(augmented_matrix, augmented_dsp, mpi_comm);
  augmented_matrix = 0.0;

  constexpr unsigned int n_lanes   = dealii::VectorizedArray<Number>::size();
  unsigned int const     n_batches = matrix_free.n_cell_batches();
  unsigned int const     n_cells   = n_batches * n_lanes;

  unsigned int const n_u_cell = matrix_free.get_dof_handler(dof_index_u).get_fe().n_dofs_per_cell();
  unsigned int const n_p_cell = matrix_free.get_dof_handler(dof_index_p).get_fe().n_dofs_per_cell();

  std::vector<unsigned int> const & lex_u =
    matrix_free.get_shape_info(dof_index_u, quad_div).lexicographic_numbering;
  AssertDimension(lex_u.size(), n_u_cell);

  // 1) Identify valid locally owned cell slots and initialize per-cell block lists
  //    B_Q[Q] = {(u_cell_slot, D_{Q, u_cell_slot})}, with B_Q[Q][0] = self block.
  std::vector<bool> cell_valid(n_cells, false);
  std::vector<std::vector<std::pair<unsigned int, dealii::FullMatrix<double>>>> B_Q(n_cells);

  for(unsigned int batch = 0; batch < n_batches; ++batch)
  {
    unsigned int const n_filled = matrix_free.n_active_entries_per_cell_batch(batch);
    for(unsigned int v = 0; v < n_filled; ++v)
    {
      unsigned int const Q = batch * n_lanes + v;
      cell_valid[Q]        = true;
      B_Q[Q].emplace_back(Q, dealii::FullMatrix<double>(n_p_cell, n_u_cell));
    }
  }

  auto get_or_add_block = [&](unsigned int const Q,
                              unsigned int const u_slot) -> dealii::FullMatrix<double> & {
    for(auto & entry : B_Q[Q])
      if(entry.first == u_slot)
        return entry.second;
    B_Q[Q].emplace_back(u_slot, dealii::FullMatrix<double>(n_p_cell, n_u_cell));
    return B_Q[Q].back().second;
  };

  // 2) Extract exact cell inverse mass matrices M_Q^{-1} of InverseMassOperator
  //    in the local FEEvaluation basis ordering of CellIntegratorP.
  //    Note: CellIntegratorP on quad_div and quad_p share the same FE basis
  //    lexicographic_numbering (independent of quadrature points).
  std::vector<unsigned int> const & lex_p_div =
    matrix_free.get_shape_info(dof_index_p, quad_div).lexicographic_numbering;
  std::vector<unsigned int> const & lex_p_mass =
    matrix_free.get_shape_info(dof_index_p, quad_p).lexicographic_numbering;
  Assert(lex_p_div == lex_p_mass, dealii::ExcInternalError());
  (void)lex_p_div;
  (void)lex_p_mass;

  std::vector<dealii::FullMatrix<double>> M_inv(n_cells);
  for(unsigned int Q = 0; Q < n_cells; ++Q)
    if(cell_valid[Q])
      M_inv[Q].reinit(n_p_cell, n_p_cell);

  {
    CellIntegrator<dim, 1, Number> pressure_mass(matrix_free, dof_index_p, quad_p);
    for(unsigned int j = 0; j < n_p_cell; ++j)
    {
      tmp_pressure = 0.0;
      for(unsigned int batch = 0; batch < n_batches; ++batch)
      {
        pressure_mass.reinit(batch);
        for(unsigned int i = 0; i < n_p_cell; ++i)
          pressure_mass.begin_dof_values()[i] = (i == j) ?
                                                  dealii::make_vectorized_array<Number>(1.0) :
                                                  dealii::make_vectorized_array<Number>(0.0);
        pressure_mass.set_dof_values(tmp_pressure);
      }

      inverse_mass_pressure.apply(tmp_pressure_2, tmp_pressure);

      for(unsigned int batch = 0; batch < n_batches; ++batch)
      {
        unsigned int const n_filled = matrix_free.n_active_entries_per_cell_batch(batch);
        pressure_mass.reinit(batch);
        pressure_mass.read_dof_values(tmp_pressure_2);
        for(unsigned int v = 0; v < n_filled; ++v)
        {
          unsigned int const Q = batch * n_lanes + v;
          for(unsigned int i = 0; i < n_p_cell; ++i)
            M_inv[Q](i, j) = double(pressure_mass.begin_dof_values()[i][v]);
        }
      }
    }

    for(unsigned int Q = 0; Q < n_cells; ++Q)
      if(cell_valid[Q])
        for(unsigned int i = 0; i < n_p_cell; ++i)
          for(unsigned int j = i + 1; j < n_p_cell; ++j)
          {
            double const sym = 0.5 * (M_inv[Q](i, j) + M_inv[Q](j, i));
            M_inv[Q](i, j)   = sym;
            M_inv[Q](j, i)   = sym;
          }
  }

  // 3) Volume integrals of DivergenceOperator on locally owned cells.
  DivergenceOperatorData<dim> const & div_data = divergence_operator.get_operator_data();
  {
    CellIntegrator<dim, dim, Number> velocity(matrix_free, dof_index_u, quad_div);
    CellIntegrator<dim, 1, Number>   pressure(matrix_free, dof_index_p, quad_div);

    for(unsigned int batch = 0; batch < n_batches; ++batch)
    {
      unsigned int const n_filled = matrix_free.n_active_entries_per_cell_batch(batch);
      pressure.reinit(batch);
      velocity.reinit(batch);

      for(unsigned int j = 0; j < n_u_cell; ++j)
      {
        for(unsigned int i = 0; i < n_u_cell; ++i)
          velocity.begin_dof_values()[i] = (i == j) ? dealii::make_vectorized_array<Number>(1.0) :
                                                      dealii::make_vectorized_array<Number>(0.0);

        if(div_data.integration_by_parts and
           div_data.formulation == FormulationVelocityDivergenceTerm::Weak)
        {
          velocity.evaluate(dealii::EvaluationFlags::values);
          divergence_operator.do_cell_integral_weak(pressure, velocity);
          pressure.integrate(dealii::EvaluationFlags::gradients);
        }
        else
        {
          velocity.evaluate(dealii::EvaluationFlags::gradients);
          divergence_operator.do_cell_integral_strong(pressure, velocity);
          pressure.integrate(dealii::EvaluationFlags::values);
        }

        for(unsigned int v = 0; v < n_filled; ++v)
        {
          unsigned int const           Q     = batch * n_lanes + v;
          dealii::FullMatrix<double> & block = B_Q[Q][0].second;
          for(unsigned int i = 0; i < n_p_cell; ++i)
            block(i, j) += double(pressure.begin_dof_values()[i][v]);
        }
      }
    }
  }

  // 4) Interior (including ghost interior faces of locally owned cells) and
  //    homogeneous boundary face integrals of DivergenceOperator.
  if(div_data.integration_by_parts)
  {
    unsigned int const n_inner       = matrix_free.n_inner_face_batches();
    unsigned int const n_boundary    = matrix_free.n_boundary_face_batches();
    unsigned int const n_ghost_inner = matrix_free.n_ghost_inner_face_batches();

    FaceIntegrator<dim, dim, Number> velocity_m(matrix_free, true, dof_index_u, quad_div);
    FaceIntegrator<dim, dim, Number> velocity_p(matrix_free, false, dof_index_u, quad_div);
    FaceIntegrator<dim, 1, Number>   pressure_m(matrix_free, true, dof_index_p, quad_div);
    FaceIntegrator<dim, 1, Number>   pressure_p(matrix_free, false, dof_index_p, quad_div);

    auto process_inner_face_range = [&](unsigned int const begin_face,
                                        unsigned int const end_face) {
      for(unsigned int face = begin_face; face < end_face; ++face)
      {
        unsigned int const n_filled  = matrix_free.n_active_entries_per_face_batch(face);
        auto const &       face_info = matrix_free.get_face_info(face);

        pressure_m.reinit(face);
        pressure_p.reinit(face);
        velocity_m.reinit(face);
        velocity_p.reinit(face);

        // unit basis vectors on interior velocity cell c_m
        for(unsigned int i = 0; i < n_u_cell; ++i)
          velocity_p.begin_dof_values()[i] = dealii::make_vectorized_array<Number>(0.0);
        velocity_p.evaluate(dealii::EvaluationFlags::values);

        for(unsigned int j = 0; j < n_u_cell; ++j)
        {
          for(unsigned int i = 0; i < n_u_cell; ++i)
            velocity_m.begin_dof_values()[i] = (i == j) ?
                                                 dealii::make_vectorized_array<Number>(1.0) :
                                                 dealii::make_vectorized_array<Number>(0.0);
          velocity_m.evaluate(dealii::EvaluationFlags::values);

          divergence_operator.do_face_integral(velocity_m, velocity_p, pressure_m, pressure_p);

          pressure_m.integrate(dealii::EvaluationFlags::values);
          pressure_p.integrate(dealii::EvaluationFlags::values);

          for(unsigned int v = 0; v < n_filled; ++v)
          {
            unsigned int const c_m = face_info.cells_interior[v];
            unsigned int const c_p = face_info.cells_exterior[v];

            if(c_m < n_cells)
            {
              Assert(cell_valid[c_m], dealii::ExcInternalError());
              dealii::FullMatrix<double> & block = get_or_add_block(c_m, c_m);
              for(unsigned int i = 0; i < n_p_cell; ++i)
                block(i, j) += double(pressure_m.begin_dof_values()[i][v]);
            }
            if(c_p < n_cells)
            {
              Assert(cell_valid[c_p], dealii::ExcInternalError());
              dealii::FullMatrix<double> & block = get_or_add_block(c_p, c_m);
              for(unsigned int i = 0; i < n_p_cell; ++i)
                block(i, j) += double(pressure_p.begin_dof_values()[i][v]);
            }
          }
        }

        // unit basis vectors on exterior velocity cell c_p
        for(unsigned int i = 0; i < n_u_cell; ++i)
          velocity_m.begin_dof_values()[i] = dealii::make_vectorized_array<Number>(0.0);
        velocity_m.evaluate(dealii::EvaluationFlags::values);

        for(unsigned int j = 0; j < n_u_cell; ++j)
        {
          for(unsigned int i = 0; i < n_u_cell; ++i)
            velocity_p.begin_dof_values()[i] = (i == j) ?
                                                 dealii::make_vectorized_array<Number>(1.0) :
                                                 dealii::make_vectorized_array<Number>(0.0);
          velocity_p.evaluate(dealii::EvaluationFlags::values);

          divergence_operator.do_face_integral(velocity_m, velocity_p, pressure_m, pressure_p);

          pressure_m.integrate(dealii::EvaluationFlags::values);
          pressure_p.integrate(dealii::EvaluationFlags::values);

          for(unsigned int v = 0; v < n_filled; ++v)
          {
            unsigned int const c_m = face_info.cells_interior[v];
            unsigned int const c_p = face_info.cells_exterior[v];

            if(c_m < n_cells)
            {
              Assert(cell_valid[c_m], dealii::ExcInternalError());
              dealii::FullMatrix<double> & block = get_or_add_block(c_m, c_p);
              for(unsigned int i = 0; i < n_p_cell; ++i)
                block(i, j) += double(pressure_m.begin_dof_values()[i][v]);
            }
            if(c_p < n_cells)
            {
              Assert(cell_valid[c_p], dealii::ExcInternalError());
              dealii::FullMatrix<double> & block = get_or_add_block(c_p, c_p);
              for(unsigned int i = 0; i < n_p_cell; ++i)
                block(i, j) += double(pressure_p.begin_dof_values()[i][v]);
            }
          }
        }
      }
    };

    process_inner_face_range(0, n_inner);
    process_inner_face_range(n_inner + n_boundary, n_inner + n_boundary + n_ghost_inner);

    // homogeneous boundary faces
    for(unsigned int face = n_inner; face < n_inner + n_boundary; ++face)
    {
      unsigned int const n_filled  = matrix_free.n_active_entries_per_face_batch(face);
      auto const &       face_info = matrix_free.get_face_info(face);
      auto const         bid       = matrix_free.get_boundary_id(face);

      pressure_m.reinit(face);
      velocity_m.reinit(face);

      for(unsigned int j = 0; j < n_u_cell; ++j)
      {
        for(unsigned int i = 0; i < n_u_cell; ++i)
          velocity_m.begin_dof_values()[i] = (i == j) ? dealii::make_vectorized_array<Number>(1.0) :
                                                        dealii::make_vectorized_array<Number>(0.0);
        velocity_m.evaluate(dealii::EvaluationFlags::values);

        divergence_operator.do_boundary_integral(velocity_m,
                                                 pressure_m,
                                                 OperatorType::homogeneous,
                                                 bid);

        pressure_m.integrate(dealii::EvaluationFlags::values);

        for(unsigned int v = 0; v < n_filled; ++v)
        {
          unsigned int const           c_m   = face_info.cells_interior[v];
          dealii::FullMatrix<double> & block = B_Q[c_m][0].second;
          for(unsigned int i = 0; i < n_p_cell; ++i)
            block(i, j) += double(pressure_m.begin_dof_values()[i][v]);
        }
      }
    }
  }

  // 5) Local triple products B_Q^T M_Q^{-1} B_Q per locally owned pressure cell Q.
  std::vector<dealii::types::global_dof_index> raw_u_dofs(n_u_cell);
  std::vector<dealii::types::global_dof_index> global_u_dofs;
  dealii::FullMatrix<double>                   B_dense;
  dealii::FullMatrix<double>                   M_inv_B;
  dealii::FullMatrix<double>                   local_aug;

  for(unsigned int Q = 0; Q < n_cells; ++Q)
  {
    if(not cell_valid[Q])
      continue;

    unsigned int const n_blocks = B_Q[Q].size();
    unsigned int const m_Q      = n_blocks * n_u_cell;

    global_u_dofs.resize(m_Q);
    B_dense.reinit(n_p_cell, m_Q);

    for(unsigned int b = 0; b < n_blocks; ++b)
    {
      unsigned int const u_slot = B_Q[Q][b].first;
      auto const         cell_it =
        matrix_free.get_cell_iterator(u_slot / n_lanes, u_slot % n_lanes, dof_index_u);
      cell_it->get_dof_indices(raw_u_dofs);
      for(unsigned int j = 0; j < n_u_cell; ++j)
      {
        global_u_dofs[b * n_u_cell + j] = raw_u_dofs[lex_u[j]];
        for(unsigned int i = 0; i < n_p_cell; ++i)
          B_dense(i, b * n_u_cell + j) = B_Q[Q][b].second(i, j);
      }
    }

    M_inv_B.reinit(n_p_cell, m_Q);
    M_inv[Q].mmult(M_inv_B, B_dense);

    local_aug.reinit(m_Q, m_Q);
    B_dense.Tmmult(local_aug, M_inv_B);

    for(unsigned int a = 0; a < m_Q; ++a)
      for(unsigned int b = a + 1; b < m_Q; ++b)
      {
        double const sym = 0.5 * (local_aug(a, b) + local_aug(b, a));
        local_aug(a, b)  = sym;
        local_aug(b, a)  = sym;
      }

    augmented_matrix.add(global_u_dofs, local_aug);
  }

  augmented_matrix.compress(dealii::VectorOperation::add);
  augmented_matrix_initialized = true;
}

template<int dim, typename Number>
void
AugmentedMomentumOperator<dim, Number>::init_system_matrix(
  dealii::TrilinosWrappers::SparseMatrix & system_matrix,
  MPI_Comm const &) const
{
  ensure_augmented_matrix_initialized();
  system_matrix.copy_from(augmented_matrix);
  system_matrix = 0.0;
}

template<int dim, typename Number>
void
AugmentedMomentumOperator<dim, Number>::calculate_system_matrix(
  dealii::TrilinosWrappers::SparseMatrix & system_matrix) const
{
  ensure_augmented_matrix_initialized();
  this->internal_calculate_system_matrix(system_matrix);
  if(augmentation_data.gamma != 0.0)
    system_matrix.add(augmentation_data.gamma, augmented_matrix);
}

template<int dim, typename Number>
template<typename PatchNumber>
void
AugmentedMomentumOperator<dim, Number>::compute_patch_matrices_cached(
  std::vector<std::vector<dealii::types::global_dof_index>> const & patch_dof_indices,
  std::vector<dealii::FullMatrix<PatchNumber>> &                    patch_matrices) const
{
  ensure_augmented_matrix_initialized();

  dealii::TrilinosWrappers::SparseMatrix system_matrix;
  system_matrix.copy_from(augmented_matrix);
  system_matrix *= augmentation_data.gamma;
  this->internal_calculate_system_matrix(system_matrix);

  dealii::SparseMatrixTools::restrict_to_full_matrices<dealii::TrilinosWrappers::SparseMatrix,
                                                       dealii::DynamicSparsityPattern,
                                                       PatchNumber>(system_matrix,
                                                                    augmented_dsp,
                                                                    patch_dof_indices,
                                                                    patch_matrices);
}
#endif

#ifdef DEAL_II_WITH_PETSC
template<int dim, typename Number>
void
AugmentedMomentumOperator<dim, Number>::init_system_matrix(
  dealii::PETScWrappers::MPI::SparseMatrix &,
  MPI_Comm const &) const
{
  AssertThrow(false,
              dealii::ExcMessage(
                "PETSc matrix assembly is not implemented for AugmentedMomentumOperator."));
}

template<int dim, typename Number>
void
AugmentedMomentumOperator<dim, Number>::calculate_system_matrix(
  dealii::PETScWrappers::MPI::SparseMatrix &) const
{
  AssertThrow(false,
              dealii::ExcMessage(
                "PETSc matrix assembly is not implemented for AugmentedMomentumOperator."));
}
#endif

template<int dim, typename Number>
void
AugmentedMomentumOperator<dim, Number>::compute_patch_matrices(
  std::vector<std::vector<dealii::types::global_dof_index>> const & patch_dof_indices,
  std::vector<dealii::FullMatrix<float>> &                          patch_matrices) const
{
#ifdef DEAL_II_WITH_TRILINOS
  compute_patch_matrices_cached(patch_dof_indices, patch_matrices);
#else
  (void)patch_dof_indices;
  (void)patch_matrices;
  AssertThrow(false,
              dealii::ExcMessage(
                "AugmentedMomentumOperator::compute_patch_matrices requires Trilinos."));
#endif
}

template<int dim, typename Number>
void
AugmentedMomentumOperator<dim, Number>::compute_patch_matrices(
  std::vector<std::vector<dealii::types::global_dof_index>> const & patch_dof_indices,
  std::vector<dealii::FullMatrix<double>> &                         patch_matrices) const
{
#ifdef DEAL_II_WITH_TRILINOS
  compute_patch_matrices_cached(patch_dof_indices, patch_matrices);
#else
  (void)patch_dof_indices;
  (void)patch_matrices;
  AssertThrow(false,
              dealii::ExcMessage(
                "AugmentedMomentumOperator::compute_patch_matrices requires Trilinos."));
#endif
}

template class AugmentedMomentumOperator<2, float>;
template class AugmentedMomentumOperator<2, double>;

template class AugmentedMomentumOperator<3, float>;
template class AugmentedMomentumOperator<3, double>;

} // namespace IncNS
} // namespace ExaDG
