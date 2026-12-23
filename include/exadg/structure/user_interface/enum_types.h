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

#ifndef EXADG_STRUCTURE_USER_INTERFACE_ENUM_TYPES_H_
#define EXADG_STRUCTURE_USER_INTERFACE_ENUM_TYPES_H_

// C/C++
#include <string>

namespace ExaDG
{
namespace Structure
{
/**************************************************************************************/
/*                                                                                    */
/*                                 MATHEMATICAL MODEL                                 */
/*                                                                                    */
/**************************************************************************************/

/*
 *  ProblemType describes which type of problem has to be solved:
 *  .) Steady: steady-state problem, i.e., no time dependence
 *  .) QuasiStatic: quasi-static problem, i.e., time dependence in loading, but no inertial terms
 *  .) Unsteady: unsteady problem, i.e., time dependence through inertial terms and loading
 *  .) InverseAnalysis: inverse analysis, i.e., given loaded state, find the material configuration
 */
enum class ProblemType
{
  Undefined,
  Steady,
  QuasiStatic,
  Unsteady,
  InverseAnalysis
};

enum class Type2D
{
  Undefined,
  PlaneStress,
  PlaneStrain
};

enum class MaterialType
{
  Undefined,
  StVenantKirchhoff,
  IncompressibleNeoHookean,
  CompressibleNeoHookean,
  IncompressibleFibrousTissue
};

/**************************************************************************************/
/*                                                                                    */
/*                                 PHYSICAL QUANTITIES                                */
/*                                                                                    */
/**************************************************************************************/

// there are currently no enums for this section



/**************************************************************************************/
/*                                                                                    */
/*                             TEMPORAL DISCRETIZATION                                */
/*                                                                                    */
/**************************************************************************************/

/*
 *  Time integration and coupling architecture for unsteady elastodynamics:
 *  .) GeneralizedAlpha: displacement-based generalized-alpha integrator.
 *  .) BDFConsistentSplitting: two-step BDF consistent splitting scheme solving
 *     an augmented momentum step followed by a physical-pressure Poisson
 *     equation for truly incompressible finite-strain hyperelasticity (J = 1).
 */
enum class TemporalDiscretizationScheme
{
  GeneralizedAlpha,
  BDFConsistentSplitting
};

/*
 *  Treatment of the cofactor pressure force -p^* cof(F) in the consistent
 *  splitting momentum step:
 *  .) Implicit: evaluate -p^* cof(F^{n+1}) implicitly in the momentum residual.
 *  .) Extrapolated: freeze -p^* cof(F^*) from extrapolated displacement.
 */
enum class CofactorTreatment
{
  Implicit,
  Extrapolated
};



/**************************************************************************************/
/*                                                                                    */
/*                               SPATIAL DISCRETIZATION                               */
/*                                                                                    */
/**************************************************************************************/

/*
 *  Polynomial degree of the scalar H^1-conforming pressure space relative to
 *  the displacement polynomial degree k_u in consistent splitting:
 *  .) MixedOrder: k_p = max(1, k_u - 1).
 *  .) EqualOrder: k_p = k_u.
 */
enum class PressureDegree
{
  MixedOrder,
  EqualOrder
};

/*
 *  Evaluation of the elastic stress divergence Div_X P_e(F_h) in the weak
 *  pressure Poisson right-hand side of consistent splitting:
 *  .) ProjectedC0: row-wise L^2 projection of P_e(F_h) onto the unconstrained
 *     continuous displacement space, evaluated using first derivatives only.
 *  .) CellHessian: cellwise divergence mu * Delta_X u_h omitting interior-face
 *     traction jumps.
 *  .) Distributional: cellwise divergence plus interior-face traction jumps.
 */
enum class StressDivergenceRecovery
{
  ProjectedC0,
  CellHessian,
  Distributional
};

/*
 *  Treatment of inadmissible deformation states with J = det(F) <= tol (see
 *  Parameters::jacobian_tolerance, default get_J_tol() = 0.001) in the
 *  nonlinear material models:
 *  .) None: J is neither checked nor modified.
 *  .) GlobalQuasiNewton: the linearization vector is only updated if the
 *     deformation field is admissible in all integration points, see
 *     NonLinearOperator::set_solution_linearization().
 *  .) LocalQuasiNewton: in integration points with an inadmissible
 *     deformation, the stored F and J of the last admissible linearization
 *     are used.
 *  .) ClampJacobian: J = tol is enforced, while F is not modified.
 *  .) IdentityShift: F is modified by adding a scaled identity such that
 *     J = tol, the scaling factor is the positive root of the quadratic
 *     (dim = 2) or cubic (dim = 3) polynomial computed via a closed formula.
 *  The last two variants modify F and J in place in the integration points,
 *  see reconstruct_admissible_F_Jm1().
 *
 *  Possible extension: enforce J = tol via an eigenvalue decomposition of F.
 */
enum class InvalidJacobianTreatment
{
  None,
  GlobalQuasiNewton,
  LocalQuasiNewton,
  ClampJacobian,
  IdentityShift
};

/*
 *  Returns true if F and J are modified in place in the integration points.
 */
constexpr bool
modify_F_and_J_in_place(InvalidJacobianTreatment const invalid_jacobian_treatment)
{
  return invalid_jacobian_treatment == InvalidJacobianTreatment::ClampJacobian or
         invalid_jacobian_treatment == InvalidJacobianTreatment::IdentityShift;
}

/*
 *  Returns the treatment to be used in the integration points outside of the
 *  material models, where only the variants modifying F and J in place matter.
 */
constexpr InvalidJacobianTreatment
get_in_place_treatment(InvalidJacobianTreatment const invalid_jacobian_treatment)
{
  return modify_F_and_J_in_place(invalid_jacobian_treatment) ? invalid_jacobian_treatment :
                                                               InvalidJacobianTreatment::None;
}

/*
 *  Data of the nonlinear material models stored in the integration points to
 *  avoid recomputing it in each evaluation, the implementation depends on the
 *  material model:
 *  .) None: nothing is stored, all quantities are computed on the fly.
 *  .) Scalars: scalar quantities are stored, e.g., J - 1, powers of J and
 *     scalar coefficients of the stress.
 *  .) ScalarsAndTensors: additionally to the scalars, tensorial quantities are
 *     stored, e.g., F, its inverse, C, its inverse, and the stress tensors.
 */
enum class CacheLevel
{
  None,
  Scalars,
  ScalarsAndTensors
};

/*
 *  Returns true if scalar quantities are stored in the integration points.
 */
constexpr bool
store_scalars(CacheLevel const cache_level)
{
  return cache_level == CacheLevel::Scalars or cache_level == CacheLevel::ScalarsAndTensors;
}

/*
 *  Returns true if tensorial quantities are stored in the integration points.
 */
constexpr bool
store_tensors(CacheLevel const cache_level)
{
  return cache_level == CacheLevel::ScalarsAndTensors;
}



/**************************************************************************************/
/*                                                                                    */
/*                                       SOLVER                                       */
/*                                                                                    */
/**************************************************************************************/

/*
 *  Preconditioner type for solution of linear system of equations
 */
enum class Preconditioner
{
  None,
  PointJacobi,
  AdditiveSchwarz,
  Multigrid,
  AMG
};

/*
 *  Treatment of inadmissible deformation states on the multigrid preconditioner
 *  levels, see InvalidJacobianTreatment. SameAsFine reproduces the fine-level
 *  treatment `invalid_jacobian_treatment` on every level.
 */
enum class MultigridLevelInvalidJacobianTreatment
{
  SameAsFine,
  None,
  GlobalQuasiNewton,
  LocalQuasiNewton,
  ClampJacobian,
  IdentityShift
};

constexpr InvalidJacobianTreatment
resolve_multigrid_level_invalid_jacobian_treatment(
  MultigridLevelInvalidJacobianTreatment const level_treatment,
  InvalidJacobianTreatment const               fine_treatment)
{
  switch(level_treatment)
  {
    case MultigridLevelInvalidJacobianTreatment::SameAsFine:
      return fine_treatment;
    case MultigridLevelInvalidJacobianTreatment::None:
      return InvalidJacobianTreatment::None;
    case MultigridLevelInvalidJacobianTreatment::GlobalQuasiNewton:
      return InvalidJacobianTreatment::GlobalQuasiNewton;
    case MultigridLevelInvalidJacobianTreatment::LocalQuasiNewton:
      return InvalidJacobianTreatment::LocalQuasiNewton;
    case MultigridLevelInvalidJacobianTreatment::ClampJacobian:
      return InvalidJacobianTreatment::ClampJacobian;
    case MultigridLevelInvalidJacobianTreatment::IdentityShift:
      return InvalidJacobianTreatment::IdentityShift;
  }

  return fine_treatment;
}

/**************************************************************************************/
/*                                                                                    */
/*                               OUTPUT AND POSTPROCESSING                            */
/*                                                                                    */
/**************************************************************************************/

// there are currently no enums for this section

} // namespace Structure
} // namespace ExaDG

#endif /* EXADG_STRUCTURE_USER_INTERFACE_ENUM_TYPES_H_ */
