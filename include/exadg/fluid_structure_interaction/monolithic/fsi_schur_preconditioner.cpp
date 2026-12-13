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
#include <deal.II/lac/solver_control.h>
#include <deal.II/lac/solver_gmres.h>
#include <deal.II/lac/vector.h>

// ExaDG
#include <exadg/fluid_structure_interaction/monolithic/fsi_schur_preconditioner.h>

namespace ExaDG
{
namespace FSI
{
namespace
{
template<typename VectorType>
struct CallbackOperator
{
  std::function<void(VectorType &, VectorType const &)> apply_fn;

  void
  vmult(VectorType & dst, VectorType const & src) const
  {
    apply_fn(dst, src);
  }
};
} // namespace

template<int dim, typename Number>
FSISchurPreconditioner<dim, Number>::FSISchurPreconditioner(Parameters const & parameters_in,
                                                            MPI_Comm const &   comm_in,
                                                            bool const         include_viscous_in)
  : parameters(parameters_in), mpi_comm(comm_in), include_viscous(include_viscous_in)
{
}

template<int dim, typename Number>
void
FSISchurPreconditioner<dim, Number>::setup(
  std::shared_ptr<SolverFluid<dim, Number>>          fluid_in,
  std::shared_ptr<SolverStructure<dim, Number>>      structure_in,
  std::shared_ptr<InterfaceCoupling<1, dim, Number>> structure_to_fluid_in)
{
  fluid     = fluid_in;
  structure = structure_in;

  bool const needs_inner_krylov =
    (parameters.schur_preconditioner_type == SchurPreconditionerType::LocalRobin) or
    (parameters.schur_preconditioner_type == SchurPreconditionerType::AddedMassDtN and
     parameters.added_mass_variant != AddedMassVariant::LowRankWoodbury);
  AssertThrow(not needs_inner_krylov or parameters.schur_solver_max_iter >= 1,
              dealii::ExcMessage(
                "FSISchurPreconditioner: SchurSolverMaxIter = 0 applies only the unperturbed "
                "structure preconditioner; set SchurSolverMaxIter >= 1 for LocalRobin or "
                "non-Woodbury AddedMassDtN."));

  if(parameters.schur_preconditioner_type != SchurPreconditionerType::StructureOnly)
  {
    added_mass_operator = std::make_shared<AddedMassDtNOperator<dim, Number>>(parameters, mpi_comm);
    added_mass_operator->setup(fluid, structure, structure_to_fluid_in);
  }
}

template<int dim, typename Number>
void
FSISchurPreconditioner<dim, Number>::update_for_step(unsigned int const time_step_number,
                                                     bool const         mesh_moved,
                                                     bool const         structure_operator_updated)
{
  if(added_mass_operator.get() == nullptr)
    return;

  bool const rebuilt = added_mass_operator->update(time_step_number, mesh_moved);

  if(parameters.schur_preconditioner_type == SchurPreconditionerType::AddedMassDtN and
     parameters.added_mass_variant == AddedMassVariant::LowRankWoodbury)
  {
    bool const rebuild_basis = rebuilt or woodbury_V.empty();
    if(rebuild_basis)
    {
      rebuild_woodbury_basis();
    }
    if(rebuild_basis or structure_operator_updated or structure->pde_operator->is_nonlinear())
    {
      update_woodbury_structure_factors();
    }
    else if(std::abs(added_mass_operator->get_added_mass_scaling() - woodbury_cached_c_am) >
            1.e-14 * std::max(1.0, std::abs(added_mass_operator->get_added_mass_scaling())))
    {
      refresh_woodbury_small_inverse();
    }
  }
}

template<int dim, typename Number>
void
FSISchurPreconditioner<dim, Number>::rebuild_woodbury_basis()
{
  unsigned long long const p_before = added_mass_operator->get_pressure_vcycles();
  added_mass_operator->build_low_rank_basis(woodbury_V, woodbury_T);
  n_woodbury_setup_pressure_vcycles += (added_mass_operator->get_pressure_vcycles() - p_before);
}

template<int dim, typename Number>
void
FSISchurPreconditioner<dim, Number>::update_woodbury_structure_factors()
{
  unsigned int const rank = woodbury_V.size();
  woodbury_Z.resize(rank);
  woodbury_G.reinit(rank, rank);

  unsigned long long const s_before = n_inner_iterations;
  for(unsigned int j = 0; j < rank; ++j)
  {
    structure->pde_operator->initialize_dof_vector(woodbury_Z[j]);
    apply_unperturbed_structure(woodbury_Z[j], woodbury_V[j]);
  }
  n_woodbury_setup_structure_vcycles += (n_inner_iterations - s_before);

  for(unsigned int i = 0; i < rank; ++i)
  {
    for(unsigned int j = 0; j < rank; ++j)
    {
      woodbury_G(i, j) = static_cast<double>(woodbury_V[i] * woodbury_Z[j]);
    }
  }

  refresh_woodbury_small_inverse();
}

template<int dim, typename Number>
void
FSISchurPreconditioner<dim, Number>::refresh_woodbury_small_inverse() const
{
  unsigned int const rank = woodbury_V.size();
  double const       c_am =
    (added_mass_operator.get() != nullptr) ? added_mass_operator->get_added_mass_scaling() : 0.0;
  woodbury_cached_c_am = c_am;

  if(rank == 0 or c_am <= 0.0)
  {
    woodbury_W_inv.reinit(0, 0);
    return;
  }

  woodbury_W_inv.reinit(rank, rank);
  for(unsigned int i = 0; i < rank; ++i)
  {
    for(unsigned int j = 0; j < rank; ++j)
    {
      double sum = 0.0;
      for(unsigned int k = 0; k < rank; ++k)
        sum += woodbury_T(i, k) * woodbury_G(k, j);
      woodbury_W_inv(i, j) = (i == j ? 1.0 : 0.0) + c_am * sum;
    }
  }
  woodbury_W_inv.gauss_jordan();
}

template<int dim, typename Number>
void
FSISchurPreconditioner<dim, Number>::solve_inner_krylov(
  VectorType &                                                  dst,
  VectorType const &                                            src,
  std::function<void(VectorType &, VectorType const &)> const & apply_op) const
{
  dst.reinit(src);

  if(parameters.schur_solver_max_iter == 0)
  {
    structure->pde_operator->apply_preconditioner(dst, src);
    n_inner_iterations += 1;
    return;
  }

  double const rhs_norm = src.l2_norm();
  if(rhs_norm == 0.0)
  {
    dst = 0.0;
    return;
  }

  CallbackOperator<VectorType> op{apply_op};
  CallbackOperator<VectorType> prec{[this](VectorType & p_dst, VectorType const & p_src) {
    structure->pde_operator->apply_preconditioner(p_dst, p_src);
  }};

  dealii::ReductionControl solver_control(parameters.schur_solver_max_iter,
                                          1.e-30,
                                          parameters.schur_solver_rel_tol);
  typename dealii::SolverFGMRES<VectorType>::AdditionalData fgmres_data;
  fgmres_data.max_basis_size = std::min(parameters.schur_solver_max_iter, 30u);
  dealii::SolverFGMRES<VectorType> solver(solver_control, fgmres_data);

  try
  {
    solver.solve(op, dst, src, prec);
  }
  catch(dealii::SolverControl::NoConvergence const &)
  {
    // Retain the best FGMRES subspace iterate when capped by max_iter.
  }

  n_inner_iterations += solver_control.last_step();
}

template<int dim, typename Number>
void
FSISchurPreconditioner<dim, Number>::apply_unperturbed_structure(VectorType &       dst,
                                                                 VectorType const & src) const
{
  solve_inner_krylov(dst, src, [this](VectorType & op_dst, VectorType const & op_src) {
    structure->pde_operator->apply_step_tangent(op_dst, op_src);
  });
}

template<int dim, typename Number>
void
FSISchurPreconditioner<dim, Number>::apply_low_rank_woodbury(VectorType &       dst,
                                                             VectorType const & src) const
{
  dst.reinit(src);
  apply_unperturbed_structure(dst, src);

  unsigned int const rank = woodbury_V.size();
  if(rank == 0)
    return;

  double const c_am = added_mass_operator->get_added_mass_scaling();
  if(c_am <= 0.0)
    return;

  // alpha = V^T y, with y = \hat{A}_{ss}^{-1} src currently stored in `dst`.
  dealii::Vector<double> alpha(rank);
  for(unsigned int i = 0; i < rank; ++i)
    alpha(i) = static_cast<double>(woodbury_V[i] * dst);

  // rhs_small = c_AM * T_r * alpha.
  dealii::Vector<double> rhs_small(rank);
  for(unsigned int i = 0; i < rank; ++i)
  {
    double sum = 0.0;
    for(unsigned int j = 0; j < rank; ++j)
      sum += woodbury_T(i, j) * alpha(j);
    rhs_small(i) = c_am * sum;
  }

  if(woodbury_W_inv.m() != rank or
     std::abs(c_am - woodbury_cached_c_am) > 1.e-14 * std::max(1.0, std::abs(c_am)))
  {
    refresh_woodbury_small_inverse();
  }

  dealii::Vector<double> eta(rank);
  woodbury_W_inv.vmult(eta, rhs_small);

  for(unsigned int j = 0; j < rank; ++j)
    dst.add(static_cast<Number>(-eta(j)), woodbury_Z[j]);
}

template<int dim, typename Number>
void
FSISchurPreconditioner<dim, Number>::vmult(VectorType & dst, VectorType const & src) const
{
  ++n_applies;

  if(parameters.schur_preconditioner_type == SchurPreconditionerType::StructureOnly)
  {
    apply_unperturbed_structure(dst, src);
    return;
  }

  if(parameters.schur_preconditioner_type == SchurPreconditionerType::LocalRobin)
  {
    solve_inner_krylov(dst, src, [this](VectorType & op_dst, VectorType const & op_src) {
      structure->pde_operator->apply_step_tangent(op_dst, op_src);
      added_mass_operator->apply_local_robin_add(op_dst, op_src, include_viscous);
    });
    return;
  }

  if(parameters.schur_preconditioner_type == SchurPreconditionerType::AddedMassDtN)
  {
    if(parameters.added_mass_variant == AddedMassVariant::LowRankWoodbury and
       not woodbury_V.empty())
    {
      apply_low_rank_woodbury(dst, src);
      return;
    }

    solve_inner_krylov(dst, src, [this](VectorType & op_dst, VectorType const & op_src) {
      structure->pde_operator->apply_step_tangent(op_dst, op_src);
      added_mass_operator->apply_added_mass_and_viscous_add(op_dst, op_src, include_viscous);
    });
    return;
  }

  AssertThrow(false, dealii::ExcMessage("Unsupported SchurPreconditionerType."));
}

template class FSISchurPreconditioner<2, float>;
template class FSISchurPreconditioner<2, double>;

template class FSISchurPreconditioner<3, float>;
template class FSISchurPreconditioner<3, double>;

} // namespace FSI
} // namespace ExaDG
