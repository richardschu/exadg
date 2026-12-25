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
   * Same as `vmult()` for vectors on the device (GPU). By default, the vectors are copied and the
   * preconditioner is applied on the CPU.
   */
  virtual void
  vmult_device(Portable::VectorDevice<value_type> &       dst,
               Portable::VectorDevice<value_type> const & src) const
  {
    VectorType src_host(src.get_partitioner()), dst_host(src.get_partitioner());
    Portable::copy_to_host(src_host, src);
    vmult(dst_host, src_host);
    Portable::copy_to_device(dst, dst_host);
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
