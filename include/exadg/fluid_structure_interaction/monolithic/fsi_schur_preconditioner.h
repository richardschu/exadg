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

#ifndef EXADG_FLUID_STRUCTURE_INTERACTION_MONOLITHIC_FSI_SCHUR_PRECONDITIONER_H_
#define EXADG_FLUID_STRUCTURE_INTERACTION_MONOLITHIC_FSI_SCHUR_PRECONDITIONER_H_

// C/C++
#include <functional>
#include <memory>
#include <vector>

// deal.II
#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/la_parallel_vector.h>

// ExaDG
#include <exadg/fluid_structure_interaction/acceleration_schemes/parameters.h>
#include <exadg/fluid_structure_interaction/monolithic/added_mass_dtn_operator.h>
#include <exadg/solvers_and_preconditioners/preconditioners/preconditioner_base.h>

namespace ExaDG
{
namespace FSI
{
/*
 * Abstract base class for FSI interface Schur-complement preconditioners
 * approximating (A_ss + S_fs)^{-1} on structure displacement vectors.
 */
template<typename Number>
class FSISchurPreconditionerBase : public PreconditionerBase<Number>
{
public:
  typedef typename PreconditionerBase<Number>::VectorType VectorType;

  virtual ~FSISchurPreconditionerBase() = default;

  virtual void
  apply_unperturbed_structure(VectorType & dst, VectorType const & src) const = 0;

  virtual std::pair<unsigned long long, unsigned long long>
  get_iteration_stats() const = 0;

  struct DetailedStats
  {
    unsigned long long n_applies                          = 0;
    unsigned long long n_structure_vcycles                = 0;
    unsigned long long n_woodbury_setup_structure_vcycles = 0;
    unsigned long long n_pressure_vcycles                 = 0;
    unsigned long long n_woodbury_setup_pressure_vcycles  = 0;
    unsigned long long n_operator_rebuilds                = 0;
  };

  virtual DetailedStats
  get_detailed_stats() const
  {
    auto const s = get_iteration_stats();
    return DetailedStats{s.first, s.second, 0ull, 0ull, 0ull, 0ull};
  }
};

/*
 * General FSI Schur-complement preconditioner hierarchy:
 *  - StructureOnly:  S_fs = 0 (algebraic Dirichlet-Neumann baseline).
 *  - LocalRobin:     S_fs = S_Robin (Badia-Nobile-Vergara local impedance).
 *  - AddedMassDtN:   S_fs = M_A [+ S_visc] (Gerbeau-Vidrascu inviscid pressure
 *                    DtN added-mass operator), with cost/robustness variants
 *                    ExactPoisson, MultigridVcycle, FrozenMesh, and
 *                    LowRankWoodbury (Sherman-Morrison-Woodbury).
 */
template<int dim, typename Number>
class FSISchurPreconditioner : public FSISchurPreconditionerBase<Number>
{
public:
  typedef typename PreconditionerBase<Number>::VectorType VectorType;

  FSISchurPreconditioner(Parameters const & parameters_in,
                         MPI_Comm const &   comm_in,
                         bool const         include_viscous_in);

  void
  setup(std::shared_ptr<SolverFluid<dim, Number>>          fluid_in,
        std::shared_ptr<SolverStructure<dim, Number>>      structure_in,
        std::shared_ptr<InterfaceCoupling<1, dim, Number>> structure_to_fluid_in);

  /*
   * Must be called after the structure operator has been linearized at the
   * current displacement iterate so LowRankWoodbury can precompute
   * Z_r = \hat{A}_{ss}^{-1} V_r when a rebuild is triggered.
   */
  void
  update_for_step(unsigned int const time_step_number,
                  bool const         mesh_moved,
                  bool const         structure_operator_updated = true);

  void
  update() override
  {
  }

  void
  vmult(VectorType & dst, VectorType const & src) const override;

  void
  apply_unperturbed_structure(VectorType & dst, VectorType const & src) const override;

  std::pair<unsigned long long, unsigned long long>
  get_iteration_stats() const override
  {
    return {n_applies, n_inner_iterations};
  }

  typename FSISchurPreconditionerBase<Number>::DetailedStats
  get_detailed_stats() const override
  {
    typename FSISchurPreconditionerBase<Number>::DetailedStats s;
    s.n_applies                          = n_applies;
    s.n_structure_vcycles                = n_inner_iterations;
    s.n_woodbury_setup_structure_vcycles = n_woodbury_setup_structure_vcycles;
    if(added_mass_operator.get() != nullptr)
    {
      s.n_pressure_vcycles                = added_mass_operator->get_pressure_vcycles();
      s.n_woodbury_setup_pressure_vcycles = n_woodbury_setup_pressure_vcycles;
      s.n_operator_rebuilds               = added_mass_operator->get_operator_rebuilds();
    }
    return s;
  }

  std::shared_ptr<AddedMassDtNOperator<dim, Number>>
  get_added_mass_operator() const
  {
    return added_mass_operator;
  }

private:
  void
  solve_inner_krylov(VectorType &                                                  dst,
                     VectorType const &                                            src,
                     std::function<void(VectorType &, VectorType const &)> const & apply_op) const;

  void
  apply_low_rank_woodbury(VectorType & dst, VectorType const & src) const;

  void
  rebuild_woodbury_basis();

  void
  update_woodbury_structure_factors();

  void
  refresh_woodbury_small_inverse() const;

  Parameters const parameters;
  MPI_Comm const   mpi_comm;
  bool const       include_viscous;

  std::shared_ptr<SolverFluid<dim, Number>>          fluid;
  std::shared_ptr<SolverStructure<dim, Number>>      structure;
  std::shared_ptr<AddedMassDtNOperator<dim, Number>> added_mass_operator;

  // Low-rank Sherman-Morrison-Woodbury data:
  // M_A \approx c_AM * V * T_r * V^T, Z = \hat{A}_{ss}^{-1} V, G = V^T Z,
  // W_inv = (I_r + c_AM * T_r * G)^{-1}.
  std::vector<VectorType>            woodbury_V;
  std::vector<VectorType>            woodbury_Z;
  dealii::FullMatrix<double>         woodbury_T;
  dealii::FullMatrix<double>         woodbury_G;
  mutable dealii::FullMatrix<double> woodbury_W_inv;
  mutable double                     woodbury_cached_c_am = -1.0;

  mutable unsigned long long n_applies                          = 0;
  mutable unsigned long long n_inner_iterations                 = 0;
  mutable unsigned long long n_woodbury_setup_structure_vcycles = 0;
  mutable unsigned long long n_woodbury_setup_pressure_vcycles  = 0;
};

} // namespace FSI
} // namespace ExaDG

#endif /* EXADG_FLUID_STRUCTURE_INTERACTION_MONOLITHIC_FSI_SCHUR_PRECONDITIONER_H_ */
