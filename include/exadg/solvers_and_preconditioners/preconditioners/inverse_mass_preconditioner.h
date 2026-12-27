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

#ifndef EXADG_SOLVERS_AND_PRECONDITIONERS_PRECONDITIONERS_INVERSE_MASS_PRECONDITIONER_H_
#define EXADG_SOLVERS_AND_PRECONDITIONERS_PRECONDITIONERS_INVERSE_MASS_PRECONDITIONER_H_

// ExaDG
#include <exadg/operators/inverse_mass_operator.h>
#include <exadg/solvers_and_preconditioners/preconditioners/preconditioner_base.h>
#include <exadg/utilities/profiler.h>

namespace ExaDG
{
/**
 * A preconditioner available for discontinuous Galerkin methods. This class is simply a wrapper
 * around the InverseMassOperator, realizing the interface defined by PreconditionerBase. It is
 * not only available for ElementType:::Hypercube, but e.g. also for ElementType::Simplex.
 *
 * Note, however, that application of this preconditioner might be expensive in case that the
 * inverse mass can not be realized as a matrix-free operator evaluation (which is the case for
 * simplex elements). In this case, you might want to use a simple Jacobi preconditioner as an
 * efficient alternative to the inverse mass preconditioner.
 */
template<int dim, int n_components, typename Number>
class InverseMassPreconditioner : public PreconditionerBase<Number>
{
public:
  typedef typename PreconditionerBase<Number>::VectorType VectorType;

  InverseMassPreconditioner(dealii::MatrixFree<dim, Number> const &   matrix_free,
                            InverseMassOperatorData<Number> const     inverse_mass_operator_data,
                            dealii::AffineConstraints<Number> const * constraints = nullptr)
    : use_global_krylov_solver(inverse_mass_operator_data.parameters.implementation_type ==
                               InverseMassType::GlobalKrylovSolver)
  {
    inverse_mass_operator.initialize(matrix_free, inverse_mass_operator_data, constraints);

    this->update_needed = false;
  }

  void
  vmult(VectorType & dst, VectorType const & src) const final
  {
    ProfilerScope const scope("Inverse mass");

    // The global solver uses dst as initial guess, but the vectors passed by
    // outer Krylov solvers might not be initialized.
    if(use_global_krylov_solver)
      dst = 0.0;

    inverse_mass_operator.apply(dst, src);
  }

  void
  vmult(VectorType &                                                        dst,
        VectorType const &                                                  src,
        std::function<void(const unsigned int, const unsigned int)> const & before,
        std::function<void(const unsigned int, const unsigned int)> const & after) const final
  {
    if(supports_fused_operations())
    {
      ProfilerScope const scope("Inverse mass");

      inverse_mass_operator.apply(dst, src, before, after);
    }
    else
      PreconditionerBase<Number>::vmult(dst, src, before, after);
  }

  bool
  supports_fused_operations() const final
  {
    return inverse_mass_operator.supports_fused_operations();
  }

  void
  update() final
  {
    inverse_mass_operator.update();

    this->update_needed = false;
  }

private:
  bool const use_global_krylov_solver;

  InverseMassOperator<dim, n_components, Number> inverse_mass_operator;
};

} // namespace ExaDG

#endif /* EXADG_SOLVERS_AND_PRECONDITIONERS_PRECONDITIONERS_INVERSE_MASS_PRECONDITIONER_H_ */
