/*  ______________________________________________________________________
 *
 *  ExaDG - High-Order Discontinuous Galerkin for the Exa-Scale
 *
 *  Copyright (C) 2021 by the ExaDG authors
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

#ifndef EXADG_SOLVERS_AND_PRECONDITIONERS_MULTIGRID_MULTIGRID_ALGORITHM_H_
#define EXADG_SOLVERS_AND_PRECONDITIONERS_MULTIGRID_MULTIGRID_ALGORITHM_H_

// deal.II
#include <deal.II/base/function_lib.h>
#include <deal.II/base/timer.h>
#include <deal.II/lac/la_parallel_vector.h>
#include <deal.II/multigrid/mg_matrix.h>
#include <deal.II/multigrid/mg_smoother.h>
#include <deal.II/multigrid/mg_tools.h>
#include <deal.II/multigrid/multigrid.h>

// ExaDG
#include <exadg/solvers_and_preconditioners/multigrid/transfer_base.h>
#include <exadg/utilities/profiler.h>
#include <exadg/utilities/timer_tree.h>

/*
 * Activate timings if desired.
 */
#define ENABLE_TIMING false

#ifndef ENABLE_TIMING
#  define ENABLE_TIMING false
#endif

namespace ExaDG
{
/*
 * Re-implementation of multigrid preconditioner (V-cycle) in order to have more direct control over
 * its individual components and avoid inner products and other expensive stuff.
 */
template<typename VectorType, typename MatrixType, typename SmootherType>
class MultigridAlgorithm
{
public:
  MultigridAlgorithm(dealii::MGLevelObject<std::shared_ptr<MatrixType>> const &   matrix,
                     dealii::MGCoarseGridBase<VectorType> const &                 coarse,
                     MultigridTransferBase<VectorType> const &                    transfer,
                     dealii::MGLevelObject<std::shared_ptr<SmootherType>> const & smoother,
                     MPI_Comm const &                                             comm,
                     unsigned int const                                           n_cycles = 1)
    : minlevel(matrix.min_level()),
      maxlevel(matrix.max_level()),
      defect(minlevel, maxlevel),
      solution(minlevel, maxlevel),
      t(minlevel, maxlevel),
      matrix(&matrix, typeid(*this).name()),
      coarse(&coarse, typeid(*this).name()),
      transfer(transfer),
      smoother(&smoother, typeid(*this).name()),
      mpi_comm(comm),
      n_cycles(n_cycles)
  {
    AssertThrow(n_cycles == 1, dealii::ExcNotImplemented());

    for(unsigned int level = minlevel; level <= maxlevel; ++level)
    {
      matrix[level]->initialize_dof_vector(solution[level]);
      defect[level] = solution[level];
      t[level]      = solution[level];
    }

    timer_tree = std::make_shared<TimerTree>();

    unsigned int const n_levels = maxlevel + 1;
    time_level_smoother.assign(n_levels, 0.0);
    time_level_residual.assign(n_levels, 0.0);
    time_level_transfer.assign(n_levels, 0.0);
  }

  void
  set_record_level_timings(bool const flag)
  {
    record_level_timings = flag;
  }

  void
  print_level_timings(dealii::ConditionalOStream const & pcout) const
  {
    if(not record_level_timings or n_vcycles == 0)
      return;

    unsigned int const n_procs =
      std::max<unsigned int>(1, dealii::Utilities::MPI::n_mpi_processes(mpi_comm));
    auto const stats = [&](double const v) {
      double const vmin = dealii::Utilities::MPI::min(v, mpi_comm);
      double const vavg = dealii::Utilities::MPI::sum(v, mpi_comm) / double(n_procs);
      double const vmax = dealii::Utilities::MPI::max(v, mpi_comm);
      return std::make_tuple(vmin, vavg, vmax);
    };

    pcout << "  Multigrid V-cycle per-level timings (" << n_vcycles
          << " V-cycles, min/avg/max across ranks):" << std::endl;
    auto const [cmin, cavg, cmax] = stats(time_coarse_solve);
    pcout << "    level " << minlevel << " (coarse solve): " << cmin << "/" << cavg << "/" << cmax
          << " s" << std::endl;
    for(unsigned int lvl = minlevel + 1; lvl <= maxlevel; ++lvl)
    {
      auto const [smin, savg, smax] = stats(time_level_smoother[lvl]);
      auto const [rmin, ravg, rmax] = stats(time_level_residual[lvl]);
      auto const [tmin, tavg, tmax] = stats(time_level_transfer[lvl]);
      pcout << "    level " << lvl << ": smoother=" << smin << "/" << savg << "/" << smax
            << " s, residual=" << rmin << "/" << ravg << "/" << rmax << " s, transfer=" << tmin
            << "/" << tavg << "/" << tmax << " s" << std::endl;
    }
  }

  template<class OtherVectorType>
  void
  vmult(const std::vector<unsigned int> & dof_renumbering,
        OtherVectorType &                 dst,
        OtherVectorType const &           src) const
  {
#if ENABLE_TIMING
    dealii::Timer timer;
#endif

    for(unsigned int i = minlevel; i < maxlevel; i++)
    {
      defect[i] = 0.0;
    }
    if(dof_renumbering.empty())
    {
      defect[maxlevel].copy_locally_owned_data_from(src);
    }
    else
    {
      for(unsigned int i = 0; i < src.locally_owned_size(); ++i)
      {
        defect[maxlevel].local_element(i) = src.local_element(dof_renumbering[i]);
      }
    }

    v_cycle(maxlevel, false);

    if(dof_renumbering.empty())
    {
      dst.copy_locally_owned_data_from(solution[maxlevel]);
    }
    else
    {
      for(unsigned int i = 0; i < src.locally_owned_size(); ++i)
      {
        dst.local_element(dof_renumbering[i]) = solution[maxlevel].local_element(i);
      }
    }

#if ENABLE_TIMING
    timer_tree->insert({"Multigrid"}, timer.wall_time());
#endif
  }

  /*
   * One V-cycle with initial guess zero, dst = V src, without renumbering
   * (for vector types without local_element(), e.g., block vectors).
   */
  template<class OtherVectorType>
  void
  vmult(OtherVectorType & dst, OtherVectorType const & src) const
  {
    for(unsigned int i = minlevel; i < maxlevel; i++)
    {
      defect[i] = 0.0;
    }
    defect[maxlevel].copy_locally_owned_data_from(src);

    v_cycle(maxlevel, false);

    dst.copy_locally_owned_data_from(solution[maxlevel]);
  }

  template<class OtherVectorType>
  unsigned int
  solve(OtherVectorType & dst, OtherVectorType const & src) const
  {
    defect[maxlevel].copy_locally_owned_data_from(src);

    solution[maxlevel].copy_locally_owned_data_from(dst);

    VectorType residual;
    (*matrix)[maxlevel]->initialize_dof_vector(residual);

    // calculate residual and check convergence
    double const norm_r_0 = calculate_residual(residual);
    double       norm_r   = norm_r_0;

    int const    max_iter = 1000;
    double const abstol   = 1.e-12;
    double const reltol   = 1.e-6;

    int  n_iter    = 0;
    bool converged = norm_r_0 < abstol;
    while(not converged)
    {
      for(unsigned int i = minlevel; i < maxlevel; i++)
      {
        defect[i] = 0.0;
      }

      v_cycle(maxlevel, true);

      // calculate residual and check convergence
      norm_r = calculate_residual(residual);
      std::cout << "Norm of residual = " << norm_r << std::endl;
      converged = (norm_r < abstol or norm_r / norm_r_0 < reltol or n_iter >= max_iter);

      ++n_iter;
    }

    dst.copy_locally_owned_data_from(solution[maxlevel]);

    return n_iter;
  }

  template<class OtherVectorType>
  double
  calculate_residual(OtherVectorType & residual) const
  {
    (*matrix)[maxlevel]->vmult(residual, solution[maxlevel]);
    residual.sadd(-1.0, 1.0, defect[maxlevel]);
    return residual.l2_norm();
  }

  std::shared_ptr<TimerTree>
  get_timings() const
  {
    return timer_tree;
  }

private:
  /**
   * Implements the V-cycle
   */
  void
  v_cycle(unsigned int const level, bool const multigrid_is_a_solver) const
  {
#if ENABLE_TIMING
    dealii::Timer timer;
#endif

    // call coarse grid solver
    if(level == minlevel)
    {
      dealii::Timer lvl_timer;
      if(record_level_timings)
        lvl_timer.restart();
#if ENABLE_TIMING
      timer.restart();
#endif

      {
        ProfilerScope const scope("Coarse solver");
        (*coarse)(level, solution[level], defect[level]);
      }

      if(record_level_timings)
      {
        time_coarse_solve += lvl_timer.wall_time();
        ++n_vcycles;
      }
#if ENABLE_TIMING
      timer_tree->insert({"Multigrid", "level " + std::to_string(level)}, timer.wall_time());
#endif
    }
    else
    {
      dealii::Timer lvl_timer;
      if(record_level_timings)
        lvl_timer.restart();
#if ENABLE_TIMING
      timer.restart();
#endif

      // pre-smoothing
      if(multigrid_is_a_solver)
      {
        ProfilerScope const scope("Smoother level", level);

        // One has to take into account the initial guess of the solution when used as a solver
        // and, therefore, call the function step().
        (*smoother)[level]->step(solution[level], defect[level]);
      }
      else
      {
        ProfilerScope const scope("Smoother level", level);

        // We can assume that solution[level] = 0 when used as a preconditioner
        // and, therefore, call the function vmult(), which makes use of this assumption
        // in order to apply optimizations (e.g., one does not need to evaluate the residual in
        // the first iteration of the smoother).
        (*smoother)[level]->vmult(solution[level], defect[level]);
      }

      if(record_level_timings)
      {
        time_level_smoother[level] += lvl_timer.wall_time();
        lvl_timer.restart();
      }

      // restriction
      {
        ProfilerScope const scope("Residual level", level);
        (*matrix)[level]->vmult_interface_down(t[level], solution[level]);
        t[level].sadd(-1.0, 1.0, defect[level]);
      }

      if(record_level_timings)
      {
        time_level_residual[level] += lvl_timer.wall_time();
        lvl_timer.restart();
      }

      {
        ProfilerScope const scope("Restriction level", level);
        transfer.restrict_and_add(level, defect[level - 1], t[level]);
      }

      if(record_level_timings)
        time_level_transfer[level] += lvl_timer.wall_time();

#if ENABLE_TIMING
      timer_tree->insert({"Multigrid", "level " + std::to_string(level)}, timer.wall_time());
#endif

      // coarse grid correction
      v_cycle(level - 1, false);

      if(record_level_timings)
        lvl_timer.restart();
#if ENABLE_TIMING
      timer.restart();
#endif

      // prolongation
      {
        ProfilerScope const scope("Prolongation level", level);
        transfer.prolongate_and_add(level, solution[level], solution[level - 1]);
      }

      if(record_level_timings)
      {
        time_level_transfer[level] += lvl_timer.wall_time();
        lvl_timer.restart();
      }

      // post-smoothing
      {
        ProfilerScope const scope("Smoother level", level);
        (*smoother)[level]->step(solution[level], defect[level]);
      }

      if(record_level_timings)
        time_level_smoother[level] += lvl_timer.wall_time();

#if ENABLE_TIMING
      timer_tree->insert({"Multigrid", "level " + std::to_string(level)}, timer.wall_time());
#endif
    }
  }

  /**
   * Coarsest level.
   */
  unsigned int minlevel;

  /**
   * Finest level.
   */
  unsigned int maxlevel;

  /**
   * Input vector for the cycle. Contains the defect of the outer method
   * projected to the multilevel vectors.
   */
  mutable dealii::MGLevelObject<VectorType> defect;

  /**
   * The solution update after the multigrid step.
   */
  mutable dealii::MGLevelObject<VectorType> solution;

  /**
   * Auxiliary vector.
   */
  mutable dealii::MGLevelObject<VectorType> t;

  /**
   * The matrix for each level.
   */
  dealii::ObserverPointer<dealii::MGLevelObject<std::shared_ptr<MatrixType>> const> matrix;

  /**
   * The matrix for each level.
   */
  dealii::ObserverPointer<dealii::MGCoarseGridBase<VectorType> const> coarse;

  /**
   * Object for grid transfer.
   */
  MultigridTransferBase<VectorType> const & transfer;

  /**
   * The smoothing object.
   */
  dealii::ObserverPointer<dealii::MGLevelObject<std::shared_ptr<SmootherType>> const> smoother;

  MPI_Comm const mpi_comm;

  unsigned int const n_cycles;

  std::shared_ptr<TimerTree> timer_tree;

  bool                        record_level_timings = false;
  mutable unsigned int        n_vcycles            = 0;
  mutable double              time_coarse_solve    = 0.0;
  mutable std::vector<double> time_level_smoother;
  mutable std::vector<double> time_level_residual;
  mutable std::vector<double> time_level_transfer;
};

} // namespace ExaDG

#endif /* EXADG_SOLVERS_AND_PRECONDITIONERS_MULTIGRID_MULTIGRID_ALGORITHM_H_ */
