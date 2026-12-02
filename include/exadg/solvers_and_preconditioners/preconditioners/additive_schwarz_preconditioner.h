/*  ______________________________________________________________________
 *
 *  ExaDG - High-Order Discontinuous Galerkin for the Exa-Scale
 *
 *  Copyright (C) 2023 by the ExaDG authors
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

#ifndef EXADG_SOLVERS_AND_PRECONDITIONERS_PRECONDITIONERS_ADDITIVE_SCHWARZ_PRECONDITIONER_H_
#define EXADG_SOLVERS_AND_PRECONDITIONERS_PRECONDITIONERS_ADDITIVE_SCHWARZ_PRECONDITIONER_H_

// ExaDG
#include <exadg/solvers_and_preconditioners/multigrid/multigrid_parameters.h>
#include <exadg/solvers_and_preconditioners/preconditioners/schwarz_preconditioner.h>

namespace ExaDG
{
/*
 * Additive Schwarz preconditioner on cell patches with direct patch solvers,
 * see SchwarzPreconditioner: the patch matrices are the cell blocks of the
 * assembled matrix. For discontinuous elements, this is a block Jacobi
 * preconditioner; for continuous elements, the cell patches overlap. The LU
 * factorizations of the patch matrices use single precision (float), also
 * for double operators.
 */
template<typename Operator>
class AdditiveSchwarzPreconditioner : public SchwarzPreconditioner<Operator, float>
{
public:
  AdditiveSchwarzPreconditioner(Operator const & underlying_operator, bool const initialize)
    : SchwarzPreconditioner<Operator, float>(underlying_operator,
                                             initialize,
                                             Schwarz::PatchType::Cell,
                                             direct_solver_data(),
                                             "Additive Schwarz preconditioner")
  {
  }

private:
  static VertexPatchData
  direct_solver_data()
  {
    VertexPatchData data;
    data.solver = VertexPatchSolver::Direct;
    return data;
  }
};

} // namespace ExaDG

#endif /* EXADG_SOLVERS_AND_PRECONDITIONERS_PRECONDITIONERS_ADDITIVE_SCHWARZ_PRECONDITIONER_H_ */
