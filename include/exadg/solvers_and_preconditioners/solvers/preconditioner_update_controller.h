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

#ifndef EXADG_SOLVERS_AND_PRECONDITIONERS_SOLVERS_PRECONDITIONER_UPDATE_CONTROLLER_H_
#define EXADG_SOLVERS_AND_PRECONDITIONERS_SOLVERS_PRECONDITIONER_UPDATE_CONTROLLER_H_

// C/C++
#include <algorithm>
#include <cmath>
#include <string>
#include <type_traits>
#include <utility>

// deal.II
#include <deal.II/base/mpi.h>

// ExaDG
#include <exadg/solvers_and_preconditioners/solvers/solver_data.h>

namespace ExaDG
{
namespace internal
{
template<typename VectorType, typename = void>
struct HasMPICommunicator : std::false_type
{
};

template<typename VectorType>
struct HasMPICommunicator<
  VectorType,
  std::void_t<decltype(std::declval<VectorType const &>().get_mpi_communicator())>> : std::true_type
{
};

template<typename VectorType, typename = void>
struct HasBlocks : std::false_type
{
};

template<typename VectorType>
struct HasBlocks<VectorType, std::void_t<decltype(std::declval<VectorType const &>().block(0))>>
  : std::true_type
{
};
} // namespace internal

/*
 * The MPI communicator of a vector, MPI_COMM_SELF for serial vectors.
 */
template<typename VectorType>
MPI_Comm
get_vector_mpi_communicator(VectorType const & vector)
{
  if constexpr(internal::HasMPICommunicator<VectorType>::value)
    return vector.get_mpi_communicator();
  else if constexpr(internal::HasBlocks<VectorType>::value)
    return get_vector_mpi_communicator(vector.block(0));
  else
    return MPI_COMM_SELF;
}

/*
 * Decides from the history of the solves of a Krylov solver whether its
 * preconditioner is to be rebuilt before the next solve, see
 * PreconditionerUpdateData:
 *
 * - iteration growth: n > X n_ref and n >= n_ref + 2, with the number of
 *   iterations n of the last solve, the reference n_ref (first solve after the
 *   last rebuild) and the factor X;
 * - cost: sum_k max(0, n_k - n_ref) t_it > f t_rebuild, summing over the
 *   solves since the reference, with the time per iteration t_it of the
 *   reference solve, the time t_rebuild of the last rebuild and the factor f.
 *
 * The cost rule assumes that a rebuild restores n_ref. With f = 1, it rebuilds
 * once the time lost to the grown iteration counts equals the time of one
 * rebuild, which keeps the total time within a factor of two of the best
 * schedule with this assumption (rent-or-buy). It contains the rule
 * (n - n_ref) t_it > t_rebuild for a single solve, and triggers earlier for
 * slowly growing iteration counts. The reference is renewed with each
 * rebuild, such that a rebuild that does not restore n_ref, e.g., since the
 * problem itself got harder, does not trigger a sequence of rebuilds.
 *
 * Both rules act before the next solve. A preconditioner that deteriorates
 * within a single step, e.g., for a moving high-contrast viscosity, is caught
 * by an iteration limit: a solve with a preconditioner not rebuilt directly
 * before it stops after twice the smallest number of iterations that triggers
 * a rebuild, and is repeated after a rebuild (KrylovSolver::solve()). A solve
 * that converges within the limit costs at most twice the number of
 * iterations that triggers a rebuild anyway, and a solve that does not
 * converge loses at most this number of iterations instead of the maximum
 * number of iterations of the solver.
 *
 * If the preconditioner deteriorates in every step, both rules come too late
 * in every step. The cost rule therefore also acts predictively: after each
 * rebuild, the loss of the first solve with the preconditioner not rebuilt
 * directly before it, (n - n_ref) t_it or the iterations of a stopped solve,
 * is measured; if it exceeds f t_rebuild, the preconditioner is rebuilt before
 * every solve. A single solve without rebuild after 4, 8, ..., 64 such
 * rebuilds measures this loss again and ends the predictive rebuilds once the
 * loss drops below f t_rebuild.
 *
 * All times have to be identical on all processes (e.g., maxima over the
 * processes), such that all processes take the same decision.
 */
class PreconditionerUpdateController
{
public:
  enum class Trigger
  {
    None,
    IterationGrowth,
    Cost,
    PredictedCost,
    ConvergenceFailure
  };

  void
  reinit(PreconditionerUpdateData const & data_in)
  {
    data = data_in;
  }

  bool
  is_active() const
  {
    return data.is_active();
  }

  Trigger
  get_trigger() const
  {
    return trigger;
  }

  void
  record_rebuild(double const wall_time)
  {
    rebuild_time      = wall_time;
    reference_pending = true;
    excess_time       = 0.0;
    trigger           = Trigger::None;
  }

  /*
   * A solve with the preconditioner not rebuilt directly before it stopped
   * after n_iterations, see get_iteration_limit(). To be called before the
   * rebuild that follows.
   */
  void
  record_stopped_solve(unsigned int const n_iterations)
  {
    if(first_stale_solve_pending)
      record_first_stale_loss(double(n_iterations) * time_per_iteration);
  }

  void
  record_solve(unsigned int const n_iterations, double const wall_time)
  {
    last_iterations = n_iterations;

    if(reference_pending)
    {
      if(n_iterations > 0)
      {
        reference_iterations      = n_iterations;
        time_per_iteration        = wall_time / double(n_iterations);
        reference_pending         = false;
        first_stale_solve_pending = true;

        if(predictive_rebuilds)
        {
          if(n_predicted_rebuilds < exploration_interval)
          {
            ++n_predicted_rebuilds;
            trigger = Trigger::PredictedCost;
          }
          else
          {
            n_predicted_rebuilds = 0;
          }
        }
      }
      return;
    }

    double const loss =
      double(std::max(n_iterations, reference_iterations) - reference_iterations) *
      time_per_iteration;
    if(first_stale_solve_pending)
      record_first_stale_loss(loss);

    excess_time += loss;

    bool const growth =
      data.iteration_growth_factor > 0.0 and
      double(n_iterations) > data.iteration_growth_factor * double(reference_iterations) and
      n_iterations >= reference_iterations + 2;

    bool const cost = data.cost_factor > 0.0 and rebuild_time > 0.0 and
                      excess_time > data.cost_factor * rebuild_time;

    if(growth)
      trigger = Trigger::IterationGrowth;
    else if(cost)
      trigger = Trigger::Cost;
    else
      trigger = Trigger::None;
  }

  /*
   * The maximum number of iterations of the next solve if the preconditioner
   * is not rebuilt before it, see above.
   */
  unsigned int
  get_iteration_limit(unsigned int const max_iter) const
  {
    if(not is_active() or reference_pending)
      return max_iter;

    // smallest number of iterations of a solve that triggers a rebuild
    unsigned int n_trigger = max_iter;
    if(data.iteration_growth_factor > 0.0)
    {
      double const n_growth = data.iteration_growth_factor * double(reference_iterations);
      n_trigger             = std::min<double>(n_trigger, std::floor(n_growth) + 1.0);
    }
    if(data.cost_factor > 0.0 and rebuild_time > 0.0 and time_per_iteration > 0.0)
    {
      double const n_cost =
        double(reference_iterations) +
        std::max(0.0, (data.cost_factor * rebuild_time - excess_time) / time_per_iteration);
      n_trigger = std::min<double>(n_trigger, std::floor(n_cost) + 1.0);
    }
    n_trigger = std::max(n_trigger, reference_iterations + 2);

    return std::min(max_iter, 2 * n_trigger);
  }

  bool
  is_predictive() const
  {
    return predictive_rebuilds;
  }

  std::string
  get_status() const
  {
    return "iterations " + std::to_string(last_iterations) + ", reference " +
           std::to_string(reference_iterations) + ", excess time " + std::to_string(excess_time) +
           " s, last rebuild " + std::to_string(rebuild_time) + " s";
  }

private:
  void
  record_first_stale_loss(double const loss)
  {
    first_stale_solve_pending = false;

    bool const rebuild_pays_off =
      data.cost_factor > 0.0 and rebuild_time > 0.0 and loss > data.cost_factor * rebuild_time;

    if(predictive_rebuilds and rebuild_pays_off)
      exploration_interval = std::min(2 * exploration_interval, max_exploration_interval);
    else
      exploration_interval = min_exploration_interval;

    predictive_rebuilds  = rebuild_pays_off;
    n_predicted_rebuilds = 0;
  }

  static unsigned int constexpr min_exploration_interval = 4;
  static unsigned int constexpr max_exploration_interval = 64;

  PreconditionerUpdateData data;

  Trigger trigger = Trigger::None;

  // the first solve is the reference also without a recorded rebuild; the
  // cost rule needs a recorded rebuild
  bool         reference_pending    = true;
  unsigned int reference_iterations = 0;
  unsigned int last_iterations      = 0;
  double       time_per_iteration   = 0.0;
  double       excess_time          = 0.0;
  double       rebuild_time         = 0.0;

  // predictive rebuilds before every solve
  bool         first_stale_solve_pending = false;
  bool         predictive_rebuilds       = false;
  unsigned int n_predicted_rebuilds      = 0;
  unsigned int exploration_interval      = min_exploration_interval;
};

inline std::string
trigger_to_string(PreconditionerUpdateController::Trigger const trigger)
{
  if(trigger == PreconditionerUpdateController::Trigger::IterationGrowth)
    return "iteration growth";
  else if(trigger == PreconditionerUpdateController::Trigger::Cost)
    return "cost";
  else if(trigger == PreconditionerUpdateController::Trigger::PredictedCost)
    return "predicted cost";
  else if(trigger == PreconditionerUpdateController::Trigger::ConvergenceFailure)
    return "convergence failure";
  return "requested";
}

} // namespace ExaDG

#endif /* EXADG_SOLVERS_AND_PRECONDITIONERS_SOLVERS_PRECONDITIONER_UPDATE_CONTROLLER_H_ */
