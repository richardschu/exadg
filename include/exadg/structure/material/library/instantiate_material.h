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

#ifndef EXADG_STRUCTURE_MATERIAL_LIBRARY_INSTANTIATE_MATERIAL_H_
#define EXADG_STRUCTURE_MATERIAL_LIBRARY_INSTANTIATE_MATERIAL_H_

/*
 * Explicit instantiations of a nonlinear material model for all combinations of
 * template parameters used in MaterialHandler::create_nonlinear_material().
 *
 * InvalidJacobianTreatment::GlobalQuasiNewton uses the instances with
 * InvalidJacobianTreatment::None, since the integration points are treated
 * identically. InvalidJacobianTreatment::LocalQuasiNewton requires
 * stable_formulation == false and CacheLevel::ScalarsAndTensors.
 */
#define EXADG_INSTANTIATE_CACHE_LEVELS(MaterialModel, dim, Number, treatment, stable) \
  template class MaterialModel<dim, Number, treatment, stable, CacheLevel::None>;     \
  template class MaterialModel<dim, Number, treatment, stable, CacheLevel::Scalars>;  \
  template class MaterialModel<dim, Number, treatment, stable, CacheLevel::ScalarsAndTensors>;

#define EXADG_INSTANTIATE_FORMULATIONS(MaterialModel, dim, Number, treatment) \
  EXADG_INSTANTIATE_CACHE_LEVELS(MaterialModel, dim, Number, treatment, true) \
  EXADG_INSTANTIATE_CACHE_LEVELS(MaterialModel, dim, Number, treatment, false)

#define EXADG_INSTANTIATE_MATERIAL(MaterialModel, dim, Number)                               \
  EXADG_INSTANTIATE_FORMULATIONS(MaterialModel, dim, Number, InvalidJacobianTreatment::None) \
  EXADG_INSTANTIATE_FORMULATIONS(MaterialModel,                                              \
                                 dim,                                                        \
                                 Number,                                                     \
                                 InvalidJacobianTreatment::ClampJacobian)                    \
  EXADG_INSTANTIATE_FORMULATIONS(MaterialModel,                                              \
                                 dim,                                                        \
                                 Number,                                                     \
                                 InvalidJacobianTreatment::IdentityShift)                    \
  template class MaterialModel<dim,                                                          \
                               Number,                                                       \
                               InvalidJacobianTreatment::LocalQuasiNewton,                   \
                               false,                                                        \
                               CacheLevel::ScalarsAndTensors>;

#endif /* EXADG_STRUCTURE_MATERIAL_LIBRARY_INSTANTIATE_MATERIAL_H_ */
