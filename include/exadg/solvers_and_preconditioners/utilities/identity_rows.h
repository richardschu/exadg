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

#ifndef EXADG_SOLVERS_AND_PRECONDITIONERS_UTILITIES_IDENTITY_ROWS_H_
#define EXADG_SOLVERS_AND_PRECONDITIONERS_UTILITIES_IDENTITY_ROWS_H_

// deal.II
#include <deal.II/base/types.h>

// ExaDG
#include <exadg/solvers_and_preconditioners/preconditioners/preconditioner_base.h>

namespace ExaDG
{
/*
 * Strongly imposed values of some locally owned degrees of freedom: the rows
 * of these degrees of freedom are replaced by identity rows, i.e.,
 * dst(i) = src(i). The right-hand side holds the prescribed values in these
 * rows. With an initial guess that holds them as well, the residual and all
 * Krylov directions vanish in these rows, and the iteration only sees the
 * operator restricted to the remaining rows and columns. Hence, symmetric
 * operators can be solved with CG.
 */
template<typename VectorType>
inline void
copy_identity_rows(VectorType &                                         dst,
                   VectorType const &                                   src,
                   std::vector<dealii::types::global_dof_index> const & rows)
{
  for(auto const row : rows)
    dst(row) = src(row);
}

template<typename Operator, typename VectorType>
class OperatorWithIdentityRows
{
public:
  OperatorWithIdentityRows(Operator const &                                     op,
                           std::vector<dealii::types::global_dof_index> const & rows)
    : op(op), rows(rows)
  {
  }

  void
  vmult(VectorType & dst, VectorType const & src) const
  {
    op.vmult(dst, src);
    copy_identity_rows(dst, src, rows);
  }

private:
  Operator const &                                     op;
  std::vector<dealii::types::global_dof_index> const & rows;
};

template<typename Number>
class PreconditionerWithIdentityRows : public PreconditionerBase<Number>
{
public:
  typedef typename PreconditionerBase<Number>::VectorType VectorType;

  PreconditionerWithIdentityRows(PreconditionerBase<Number> & preconditioner,
                                 std::vector<dealii::types::global_dof_index> const & rows)
    : preconditioner(preconditioner), rows(rows)
  {
    this->update_needed = preconditioner.needs_update();
  }

  void
  vmult(VectorType & dst, VectorType const & src) const final
  {
    preconditioner.vmult(dst, src);
    copy_identity_rows(dst, src, rows);
  }

  void
  update() final
  {
    preconditioner.update();
    this->update_needed = preconditioner.needs_update();
  }

  std::shared_ptr<TimerTree>
  get_timings() const final
  {
    return preconditioner.get_timings();
  }

private:
  PreconditionerBase<Number> &                         preconditioner;
  std::vector<dealii::types::global_dof_index> const & rows;
};

} // namespace ExaDG

#endif /* EXADG_SOLVERS_AND_PRECONDITIONERS_UTILITIES_IDENTITY_ROWS_H_ */
