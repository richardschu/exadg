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

#ifndef EXADG_STRUCTURE_USER_INTERFACE_BOUNDARY_DESCRIPTOR_H_
#define EXADG_STRUCTURE_USER_INTERFACE_BOUNDARY_DESCRIPTOR_H_

// deal.II
#include <deal.II/base/function.h>
#include <deal.II/base/types.h>
#include <deal.II/fe/component_mask.h>

// ExaDG
#include <exadg/functions_and_boundary_conditions/container_interface_data.h>

namespace ExaDG
{
namespace Structure
{
enum class BoundaryType
{
  Undefined,
  Dirichlet,
  DirichletCached,
  DirichletNormal,
  Neumann,
  NeumannCached,
  RobinSpringDashpotPressure
};

// Parameters for the Robin boundary condition
struct RobinParameters
{
  RobinParameters()
    : velocity_normal_projection(false),
      displacement_normal_projection(false),
      velocity_coefficient_c(0.0),
      displacement_coefficient_k(0.0),
      pressure_value(0.0),
      pressure_ramp_time(0.0)
  {
  }

  RobinParameters(bool const   velocity_normal_projection,
                  bool const   displacement_normal_projection,
                  double const velocity_coefficient_c,
                  double const displacement_coefficient_k,
                  double const pressure_value,
                  double const pressure_ramp_time)
    : velocity_normal_projection(velocity_normal_projection),
      displacement_normal_projection(displacement_normal_projection),
      velocity_coefficient_c(velocity_coefficient_c),
      displacement_coefficient_k(displacement_coefficient_k),
      pressure_value(pressure_value),
      pressure_ramp_time(pressure_ramp_time)
  {
  }

  // Parameters for the Robin boundary condition of the form
  // Consider the normal projection of the velocity and displacement vector, i.e., consider
  // + ( v_h, k * d_h + c * d/dt(d_h) + eta(t, pressure_ramp_time) * p * N ),
  // penalizing all vector components, or
  // + ( v_h, k * N * (d_h . N) + c * N . (d/dt(d_h) . N) + eta(t, pressure_ramp_time) * p * N )
  // penalizing only the normal component.
  bool velocity_normal_projection;
  bool displacement_normal_projection;

  // Penalty parameter c and k in the equation above.
  double velocity_coefficient_c;
  double displacement_coefficient_k;

  // Exterior pressure value p in the equation above.
  double pressure_value;

  // The exterior pressure scaling function is ramped via eta(t, t_ramp) where `pressure_ramp_time`
  // is the time from which on the full load is applied.
  double pressure_ramp_time;
};

template<int dim>
struct BoundaryDescriptor
{
  // Dirichlet
  std::map<dealii::types::boundary_id, std::shared_ptr<dealii::Function<dim>>> dirichlet_bc;

  // Initial acceleration prescribed on Dirichlet boundary:
  // This data structure will only be used if the initial_acceleration is not set in FieldFunctions.
  // Moreover, this data structure will only be used for unsteady problems.
  std::map<dealii::types::boundary_id, std::shared_ptr<dealii::Function<dim>>>
    dirichlet_bc_initial_acceleration;

  // Optional analytical boundary acceleration d^2 g_D / dt^2 on Dirichlet
  // boundaries for the consistent splitting PPE Neumann condition; if empty for
  // a boundary ID, the BDF boundary acceleration is evaluated instead.
  std::map<dealii::types::boundary_id, std::shared_ptr<dealii::Function<dim>>>
    dirichlet_bc_acceleration;

  // ComponentMask
  // If a certain boundary ID is not inserted into this map, it is assumed that all components are
  // active, in analogy to the default constructor of dealii::ComponentMask.
  std::map<dealii::types::boundary_id, dealii::ComponentMask> dirichlet_bc_component_mask;

  // Another type of Dirichlet boundary condition where the Dirichlet values come
  // from the solution on another domain that is in contact with the actual domain
  // of interest at the given boundary (this type of Dirichlet boundary condition
  // is required for the ALE mesh deformation problem in fluid-structure interaction).
  // ComponentMask is not implemented/available for this type of boundary condition.
  std::set<dealii::types::boundary_id> dirichlet_cached_bc;

  // Zero normal displacement imposed strongly via constraints (continuous
  // Galerkin only), while the tangential traction vanishes. Requires the
  // global-coarsening branch of multigrid, see MultigridPreconditionerBase.
  std::set<dealii::types::boundary_id> dirichlet_normal_bc;

  // Neumann
  std::map<dealii::types::boundary_id, std::shared_ptr<dealii::Function<dim>>> neumann_bc;

  // Parameters for the Robin boundary condition.
  mutable std::map<dealii::types::boundary_id, RobinParameters> robin_bc;

  // another type of Neumann boundary condition where the traction force comes
  // from the solution on another domain that is in contact with the actual domain
  // of interest at the given boundary (this type of Neumann boundary condition
  // is required for fluid-structure interaction problems)
  std::set<dealii::types::boundary_id> neumann_cached_bc;

  inline DEAL_II_ALWAYS_INLINE //
    BoundaryType
    get_boundary_type(dealii::types::boundary_id const & boundary_id) const
  {
    if(this->dirichlet_bc.find(boundary_id) != this->dirichlet_bc.end())
      return BoundaryType::Dirichlet;
    else if(this->dirichlet_cached_bc.find(boundary_id) != this->dirichlet_cached_bc.end())
      return BoundaryType::DirichletCached;
    else if(this->dirichlet_normal_bc.find(boundary_id) != this->dirichlet_normal_bc.end())
      return BoundaryType::DirichletNormal;
    else if(this->neumann_bc.find(boundary_id) != this->neumann_bc.end())
      return BoundaryType::Neumann;
    else if(this->neumann_cached_bc.find(boundary_id) != this->neumann_cached_bc.end())
      return BoundaryType::NeumannCached;
    else if(this->robin_bc.find(boundary_id) != this->robin_bc.end() and
            this->neumann_cached_bc.find(boundary_id) == this->neumann_cached_bc.end())
    {
      // In fluid--structure interaction, the interface is a `BoundaryType::NeumannCached`, where we
      // also evaluate a Robin term, but `BoundaryType::RobinSpringDashpotPressure` refers to
      // spring/dashpot support, which does not include the interface traction term in the FSI case.
      return BoundaryType::RobinSpringDashpotPressure;
    }

    AssertThrow(false,
                dealii::ExcMessage(
                  "Could not find a boundary type to the specified boundary_id = " +
                  std::to_string(boundary_id) +
                  ". A possible reason is that you "
                  "forgot to define a boundary condition for this boundary_id, or "
                  "that the boundary type associated to this boundary has not been "
                  "implemented."));

    return BoundaryType::Undefined;
  }

  inline DEAL_II_ALWAYS_INLINE //
    void
    verify_boundary_conditions(
      dealii::types::boundary_id const             boundary_id,
      std::set<dealii::types::boundary_id> const & periodic_boundary_ids) const
  {
    unsigned int counter = 0;
    if(dirichlet_bc.find(boundary_id) != dirichlet_bc.end())
    {
      counter++;

      AssertThrow(
        dirichlet_bc_component_mask.find(boundary_id) != dirichlet_bc_component_mask.end(),
        dealii::ExcMessage(
          "dirichlet_bc_component_mask must contain the same boundary IDs as dirichlet_bc."));

      AssertThrow(
        dirichlet_bc_initial_acceleration.find(boundary_id) !=
          dirichlet_bc_initial_acceleration.end(),
        dealii::ExcMessage(
          "dirichlet_bc_initial_acceleration must contain the same boundary IDs as dirichlet_bc."));
    }

    if(dirichlet_cached_bc.find(boundary_id) != dirichlet_cached_bc.end())
      counter++;

    if(dirichlet_normal_bc.find(boundary_id) != dirichlet_normal_bc.end())
      counter++;

    if(neumann_bc.find(boundary_id) != neumann_bc.end())
      counter++;

    if(robin_bc.find(boundary_id) != robin_bc.end())
      counter++;

    if(neumann_cached_bc.find(boundary_id) != neumann_cached_bc.end())
      counter++;

    if(periodic_boundary_ids.find(boundary_id) != periodic_boundary_ids.end())
      counter++;

    AssertThrow(counter == 1,
                dealii::ExcMessage("Boundary face with non-unique boundary type found."));
  }

  void
  set_dirichlet_cached_data(
    std::shared_ptr<ContainerInterfaceData<1, dim, double> const> interface_data) const
  {
    dirichlet_cached_data = interface_data;
  }

  void
  set_neumann_cached_data(
    std::shared_ptr<ContainerInterfaceData<1, dim, double> const> interface_data) const
  {
    neumann_cached_data = interface_data;
  }

  std::shared_ptr<ContainerInterfaceData<1, dim, double> const>
  get_dirichlet_cached_data() const
  {
    AssertThrow(dirichlet_cached_data.get(),
                dealii::ExcMessage("Pointer to ContainerInterfaceData has not been initialized."));

    return dirichlet_cached_data;
  }

  std::shared_ptr<ContainerInterfaceData<1, dim, double> const>
  get_neumann_cached_data() const
  {
    AssertThrow(neumann_cached_data.get(),
                dealii::ExcMessage("Pointer to ContainerInterfaceData has not been initialized."));

    return neumann_cached_data;
  }

  std::map<dealii::types::boundary_id, RobinParameters>
  get_robin_bc() const
  {
    return robin_bc;
  }

  void
  set_robin_bc(std::map<dealii::types::boundary_id, RobinParameters> const & robin_bc_in) const
  {
    this->robin_bc = robin_bc_in;
  }

private:
  mutable std::shared_ptr<ContainerInterfaceData<1, dim, double> const> dirichlet_cached_data;
  mutable std::shared_ptr<ContainerInterfaceData<1, dim, double> const> neumann_cached_data;
};

} // namespace Structure
} // namespace ExaDG

#endif /* EXADG_STRUCTURE_USER_INTERFACE_BOUNDARY_DESCRIPTOR_H_ */
