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

#ifndef EXADG_SOLVERS_AND_PRECONDITIONERS_PRECONDITIONERS_PRECONDITIONER_BASE_H_
#define EXADG_SOLVERS_AND_PRECONDITIONERS_PRECONDITIONERS_PRECONDITIONER_BASE_H_

// C/C++
#include <functional>
#include <string>
#include <vector>

// deal.II
#include <deal.II/base/types.h>
#include <deal.II/lac/la_parallel_vector.h>

// ExaDG
#include <exadg/matrix_free/portable/vector.h>
#include <exadg/utilities/timer_tree.h>

namespace ExaDG
{
struct MultigridDiagnosticInfo
{
  bool                                          is_multigrid = false;
  unsigned int                                  n_levels     = 0;
  std::string                                   mg_type;
  std::string                                   coarse_solver;
  std::vector<unsigned int>                     level_h;
  std::vector<unsigned int>                     level_degree;
  std::vector<dealii::types::global_cell_index> level_global_cells;
  std::vector<dealii::types::global_dof_index>  level_global_dofs;
  unsigned long long                            coarse_solve_calls       = 0;
  unsigned long long                            coarse_solver_iterations = 0;
};

template<typename value_type>
class PreconditionerBase
{
public:
  typedef dealii::LinearAlgebra::distributed::Vector<value_type> VectorType;

  PreconditionerBase() : update_needed(true)
  {
  }

  virtual ~PreconditionerBase()
  {
  }

  virtual bool
  needs_update() const
  {
    return update_needed;
  }

  virtual void
  vmult(VectorType & dst, VectorType const & src) const = 0;

  /*
   * Same as `vmult()`, but executes `before` and `after` on ranges of locally owned vector entries
   * before the entries of `dst` are first written and after they are final, respectively.
   * Preconditioners implemented as a loop over the cells can fuse these operations into the loop to
   * use data that is still in the cache.
   */
  virtual void
  vmult(VectorType &                                                        dst,
        VectorType const &                                                  src,
        std::function<void(const unsigned int, const unsigned int)> const & before,
        std::function<void(const unsigned int, const unsigned int)> const & after) const
  {
    before(0, dst.locally_owned_size());
    vmult(dst, src);
    after(0, dst.locally_owned_size());
  }

  /*
   * Returns true if `before` and `after` are fused into a loop over the cells in `vmult()`.
   */
  virtual bool
  supports_fused_operations() const
  {
    return false;
  }

  /*
   * Returns true if `vmult_device()` is implemented. Otherwise, the solvers on the device (GPU)
   * copy the vectors and call `vmult()`.
   */
  virtual bool
  is_implemented_on_device() const
  {
    return false;
  }

  /*
   * Same as `vmult()` for vectors on the device (GPU).
   */
  virtual void
  vmult_device(Portable::VectorDevice<value_type> &,
               Portable::VectorDevice<value_type> const &) const
  {
    AssertThrow(false, dealii::ExcMessage("This preconditioner is not implemented on the device."));
  }

  /*
   * Returns the preconditioner in single precision for the solvers with mixed precision on the
   * device (GPU), which convert the vectors and call `vmult_device()` if it is not available. It
   * has to be updated by `update()`.
   */
  virtual PreconditionerBase<float> const *
  get_single_precision_preconditioner() const
  {
    return nullptr;
  }

  virtual void
  update() = 0;

  virtual std::shared_ptr<TimerTree>
  get_timings() const
  {
    return std::make_shared<TimerTree>();
  }

  virtual MultigridDiagnosticInfo
  get_multigrid_diagnostic_info() const
  {
    return MultigridDiagnosticInfo{};
  }

protected:
  bool update_needed;
};

} // namespace ExaDG

#endif /* EXADG_SOLVERS_AND_PRECONDITIONERS_PRECONDITIONERS_PRECONDITIONER_BASE_H_ */
