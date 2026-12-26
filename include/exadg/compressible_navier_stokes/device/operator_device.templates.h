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

#ifndef EXADG_COMPRESSIBLE_NAVIER_STOKES_DEVICE_OPERATOR_DEVICE_TEMPLATES_H_
#define EXADG_COMPRESSIBLE_NAVIER_STOKES_DEVICE_OPERATOR_DEVICE_TEMPLATES_H_

// ExaDG
#include <exadg/compressible_navier_stokes/device/kernels.h>
#include <exadg/compressible_navier_stokes/device/operator_device.h>
#include <exadg/functions_and_boundary_conditions/evaluate_functions.h>
#include <exadg/matrix_free/integrators.h>
#include <exadg/matrix_free/portable/cell_operator.h>
#include <exadg/matrix_free/portable/face_operator.h>
#include <exadg/matrix_free/portable/inverse_mass_operator.h>

namespace ExaDG
{
namespace CompNS
{
namespace DeviceImplementation
{
/**
 * Spatial operator on the device for the convective term, the viscous term, or both.
 */
template<int dim, typename Number>
class FluxOperatorBase
{
public:
  typedef Portable::VectorDevice<Number> VectorType;

  virtual ~FluxOperatorBase() = default;

  virtual void
  evaluate(VectorType & dst, VectorType const & src, Number const time) = 0;

  virtual Portable::GroupPartitioner const &
  get_group_partitioner() const = 0;
};

template<int dim, int degree, int n_q_points_1d, typename Number, bool convective, bool viscous>
class FluxOperator : public FluxOperatorBase<dim, Number>
{
public:
  typedef typename FluxOperatorBase<dim, Number>::VectorType VectorType;

  typedef Kernel<dim, Number, convective, viscous> FluxKernel;

  FluxOperator(OperatorDeviceData<dim, Number> const & data)
    : data(data), quad_index(convective ? data.quad_index_convective : data.quad_index_viscous)
  {
    dealii::MatrixFree<dim, Number> const & matrix_free = *data.matrix_free;

    dealii::AffineConstraints<Number> constraints;
    constraints.close();

    Parameters const & param = *data.param;
    kernel.gamma             = param.heat_capacity_ratio;
    kernel.R                 = param.specific_gas_constant;
    if(viscous)
    {
      kernel.dynamic_viscosity    = param.dynamic_viscosity;
      kernel.thermal_conductivity = param.thermal_conductivity;
    }

    cell_operator.initialize(matrix_free, constraints, data.dof_index, quad_index, kernel);

    face_operator = std::make_shared<FaceOperator>();
    face_operator->reinit(matrix_free, data.dof_index, quad_index, get_group_partitioner());
    cell_operator.set_additional_operator(face_operator);

    kernel.n_inner_faces = face_operator->n_inner_faces();

    if(viscous)
    {
      auto const penalty_parameter = Portable::create_shared_view(face_operator->get_group(),
                                                                  kernel.penalty_parameter,
                                                                  "penalty_parameter",
                                                                  face_operator->n_faces());
      for_each_face(0,
                    [&](unsigned int const batch, unsigned int const v, unsigned int const face) {
                      penalty_parameter(face) = data.penalty_parameter[batch][v];
                    });
      penalty_parameter.copy_to_device(kernel.penalty_parameter);
    }

    n_boundary_faces = face_operator->n_faces() - kernel.n_inner_faces;

    auto const boundary_types = Portable::create_shared_view(face_operator->get_group(),
                                                             kernel.boundary_types,
                                                             "boundary_types",
                                                             n_boundary_faces);
    for_each_face(matrix_free.n_inner_face_batches(),
                  [&](unsigned int const batch, unsigned int const, unsigned int const face) {
                    auto const   id = matrix_free.get_boundary_id(batch);
                    auto const & bc = *data.boundary_descriptor;

                    BoundaryTypes & types       = boundary_types(face - kernel.n_inner_faces);
                    types.density_is_dirichlet  = is_dirichlet(bc.density, id);
                    types.velocity_is_dirichlet = is_dirichlet(bc.velocity, id);
                    types.pressure_is_dirichlet = is_dirichlet(bc.pressure, id);
                    types.energy_is_dirichlet   = is_dirichlet(bc.energy, id);
                    types.energy_is_temperature =
                      bc.energy.get_boundary_variable(id) == EnergyBoundaryVariable::Temperature;
                  });
    boundary_types.copy_to_device(kernel.boundary_types);

    if(n_boundary_faces > 0)
      boundary_values = std::make_shared<Portable::SharedView<BoundaryValues>>(
        Portable::create_shared_view(face_operator->get_group(),
                                     kernel.boundary_values,
                                     "boundary_values",
                                     n_boundary_faces,
                                     FaceOperator::Integrator::n_q_points,
                                     FluxKernel::n_boundary_values));

    cell_operator.set_kernel(kernel);
    face_operator->set_kernel(kernel);
  }

  void
  evaluate(VectorType & dst, VectorType const & src, Number const time) final
  {
    update_boundary_values(time);

    cell_operator.vmult(dst, src);
  }

  Portable::GroupPartitioner const &
  get_group_partitioner() const final
  {
    return cell_operator.get_group_partitioner();
  }

private:
  typedef Portable::CellOperator<dim, degree, dim + 2, Number, FluxKernel, n_q_points_1d>
    CellOperator;
  typedef Portable::FaceOperator<dim, degree, dim + 2, Number, FluxKernel, n_q_points_1d>
                                              FaceOperator;
  typedef typename FluxKernel::BoundaryValues BoundaryValues;

  static bool
  is_dirichlet(BoundaryDescriptorStd<dim> const & bc, dealii::types::boundary_id const id)
  {
    return bc.get_boundary_type(id) == BoundaryType::Dirichlet;
  }

  template<typename Function>
  void
  for_each_face(unsigned int const first_batch, Function const & function) const
  {
    dealii::MatrixFree<dim, Number> const & matrix_free = *data.matrix_free;
    for(unsigned int batch = first_batch;
        batch < matrix_free.n_inner_face_batches() + matrix_free.n_boundary_face_batches();
        ++batch)
      for(unsigned int v = 0; v < matrix_free.n_active_entries_per_face_batch(batch); ++v)
        function(batch, v, face_operator->get_face_index(batch, v));
  }

  /**
   * Evaluates the functions of the boundary conditions on the CPU. The memory on the device does
   * not change, i.e. the kernels do not have to be set again.
   */
  void
  update_boundary_values(Number const time)
  {
    if(n_boundary_faces == 0)
      return;

    dealii::MatrixFree<dim, Number> const & matrix_free = *data.matrix_free;

    unsigned int const begin = matrix_free.n_inner_face_batches();
    unsigned int const end   = begin + matrix_free.n_boundary_face_batches();

    // The memory is not used by the previous call anymore.
    boundary_values->synchronize();

    BoundaryDescriptor<dim> const & bc = *data.boundary_descriptor;

    ::FaceIntegrator<dim, dim + 2, Number> integrator(matrix_free,
                                                      true,
                                                      data.dof_index,
                                                      quad_index);
    for(unsigned int batch = begin; batch < end; ++batch)
    {
      integrator.reinit(batch);

      dealii::types::boundary_id const id      = matrix_free.get_boundary_id(batch);
      unsigned int const               n_lanes = matrix_free.n_active_entries_per_face_batch(batch);

      for(unsigned int q = 0; q < integrator.n_q_points; ++q)
      {
        auto const q_points = integrator.quadrature_point(q);

        auto const store = [&](unsigned int const                      index,
                               dealii::VectorizedArray<Number> const & value) {
          for(unsigned int v = 0; v < n_lanes; ++v)
            (*boundary_values)(face_operator->get_face_index(batch, v) - kernel.n_inner_faces,
                               q,
                               index) = value[v];
        };

        // Neumann boundary conditions are only relevant for velocity and energy in the viscous
        // term.
        auto const get_function = [&](BoundaryDescriptorStd<dim> const & descriptor,
                                      bool const neumann_is_relevant) -> dealii::Function<dim> * {
          if(is_dirichlet(descriptor, id))
            return descriptor.dirichlet_bc.find(id)->second.get();
          else if(neumann_is_relevant)
            return descriptor.neumann_bc.find(id)->second.get();
          else
            return nullptr;
        };

        if(auto const function = get_function(bc.density, false))
          store(0, FunctionEvaluator<0, dim, Number>::value(*function, q_points, time));
        if(auto const function = get_function(bc.velocity, viscous))
        {
          auto const value = FunctionEvaluator<1, dim, Number>::value(*function, q_points, time);
          for(unsigned int d = 0; d < dim; ++d)
            store(1 + d, value[d]);
        }
        if(auto const function = get_function(bc.pressure, false))
          store(1 + dim, FunctionEvaluator<0, dim, Number>::value(*function, q_points, time));
        if(auto const function = get_function(bc.energy, viscous))
          store(2 + dim, FunctionEvaluator<0, dim, Number>::value(*function, q_points, time));
      }
    }

    boundary_values->copy_to_device(kernel.boundary_values);
  }

  OperatorDeviceData<dim, Number> const data;

  unsigned int const quad_index;

  FluxKernel kernel;

  // boundary faces of all ranks that share the device
  unsigned int n_boundary_faces = 0;

  std::shared_ptr<Portable::SharedView<BoundaryValues>> boundary_values;

  CellOperator cell_operator;

  std::shared_ptr<FaceOperator> face_operator;
};

/**
 * Body force, see BodyForceOperator for the CPU.
 */
template<int dim, typename Number>
struct BodyForceKernel
{
  static constexpr dealii::EvaluationFlags::EvaluationFlags evaluate =
    dealii::EvaluationFlags::values;
  static constexpr dealii::EvaluationFlags::EvaluationFlags integrate =
    dealii::EvaluationFlags::values;

  template<typename Integrator>
  DEAL_II_HOST_DEVICE void
  operator()(Integrator & integrator, int const q) const
  {
    auto const point = Portable::get_quadrature_point(integrator, q);
    auto const value = integrator.get_value(q);

    dealii::Tensor<1, dim + 2, Number> result;
    for(unsigned int c = 0; c < dim + 2; ++c)
      result[c] = values(point.cell, point.q, c);
    for(unsigned int d = 0; d < dim; ++d)
      result[1 + dim] += result[1 + d] * value[1 + d] / value[0];

    integrator.submit_value(result, q);
  }

  // cell, quadrature point, component
  Kokkos::View<Number ***, dealii::MemorySpace::Default::kokkos_space> values;
};

template<int dim, int degree, typename Number>
class OperatorDeviceImplementation : public OperatorDevice<Number>
{
public:
  typedef typename OperatorDevice<Number>::VectorType VectorType;

  OperatorDeviceImplementation(OperatorDeviceData<dim, Number> const & data) : data(data)
  {
    dealii::MatrixFree<dim, Number> const & matrix_free = *data.matrix_free;

    // Evaluate both terms at once if the quadrature rules are the same.
    unsigned int const n_q_points_1d_convective = get_n_q_points_1d(data.quad_index_convective);
    unsigned int const n_q_points_1d_viscous    = get_n_q_points_1d(data.quad_index_viscous);

    if(not(data.evaluate_viscous_term))
      flux_operators.push_back(create_flux_operator<true, false>(n_q_points_1d_convective));
    else if(n_q_points_1d_convective == n_q_points_1d_viscous)
      flux_operators.push_back(create_flux_operator<true, true>(n_q_points_1d_convective));
    else
    {
      flux_operators.push_back(create_flux_operator<true, false>(n_q_points_1d_convective));
      flux_operators.push_back(create_flux_operator<false, true>(n_q_points_1d_viscous));
      this->initialize_dof_vector(tmp);
    }

    inverse_mass_operator.initialize(matrix_free,
                                     data.dof_index,
                                     data.quad_index_standard,
                                     get_group_partitioner());

    if(data.param->right_hand_side)
    {
      dealii::AffineConstraints<Number> constraints;
      constraints.close();

      body_force_operator.initialize(matrix_free,
                                     constraints,
                                     data.dof_index,
                                     data.quad_index_standard);
      // allocate the memory on the device
      get_body_force_values();
      body_force_operator.set_kernel(body_force_kernel);
      this->initialize_dof_vector(tmp);
    }
  }

  Portable::GroupPartitioner const &
  get_group_partitioner() const final
  {
    return flux_operators[0]->get_group_partitioner();
  }

  void
  evaluate(VectorType & dst, VectorType const & src, Number const time) const final
  {
    flux_operators[0]->evaluate(dst, src, time);
    for(unsigned int i = 1; i < flux_operators.size(); ++i)
    {
      flux_operators[i]->evaluate(tmp, src, time);
      dst += tmp;
    }

    // shift viscous and convective terms to the right-hand side of the equation
    if(data.param->right_hand_side)
    {
      update_body_force(time);
      body_force_operator.vmult(tmp, src);
      dst.sadd(Number(-1.0), Number(1.0), tmp);
    }
    else
      dst *= Number(-1.0);

    inverse_mass_operator.apply(dst, dst);
  }

private:
  unsigned int
  get_n_q_points_1d(unsigned int const quad_index) const
  {
    return data.matrix_free->get_quadrature(quad_index).get_tensor_basis()[0].size();
  }

  template<bool convective, bool viscous>
  std::shared_ptr<FluxOperatorBase<dim, Number>>
  create_flux_operator(unsigned int const n_q_points_1d) const
  {
    // the quadrature rules of enum class QuadratureRule
    int constexpr standard = degree + 1, overintegration_32k = degree + (degree + 2) / 2,
                  overintegration_2k = 2 * degree + 1;

    if(n_q_points_1d == standard)
      return std::make_shared<FluxOperator<dim, degree, standard, Number, convective, viscous>>(
        data);
    else if(n_q_points_1d == overintegration_32k)
      return std::make_shared<
        FluxOperator<dim, degree, overintegration_32k, Number, convective, viscous>>(data);
    else if(n_q_points_1d == overintegration_2k)
      return std::make_shared<
        FluxOperator<dim, degree, overintegration_2k, Number, convective, viscous>>(data);

    AssertThrow(false, dealii::ExcMessage("Quadrature rule is not implemented on the device."));
    return nullptr;
  }

  /**
   * Returns a view on the CPU to fill the values of all ranks that share the device.
   */
  auto
  get_body_force_values() const
  {
    return Portable::create_shared_view(get_group_partitioner().get_group(),
                                        body_force_kernel.values,
                                        "body_force",
                                        body_force_operator.get_matrix_free().n_cells(),
                                        dealii::Utilities::pow(degree + 1, dim),
                                        dim + 2);
  }

  void
  update_body_force(Number const time) const
  {
    dealii::MatrixFree<dim, Number> const & matrix_free = *data.matrix_free;

    Portable::MatrixFree<dim, Number> const & matrix_free_device =
      body_force_operator.get_matrix_free();

    auto const values = get_body_force_values();

    CellIntegrator<dim, dim + 2, Number> integrator(matrix_free,
                                                    data.dof_index,
                                                    data.quad_index_standard);

    for(unsigned int batch = 0; batch < matrix_free.n_cell_batches(); ++batch)
    {
      integrator.reinit(batch);

      unsigned int const first_cell = matrix_free_device.get_cell_index(batch, 0);
      unsigned int const n_lanes    = matrix_free.n_active_entries_per_cell_batch(batch);
      for(unsigned int q = 0; q < integrator.n_q_points; ++q)
      {
        auto const                            q_points = integrator.quadrature_point(q);
        dealii::VectorizedArray<Number> const density =
          FunctionEvaluator<0, dim, Number>::value(*data.field_functions->right_hand_side_density,
                                                   q_points,
                                                   time);
        auto const velocity =
          FunctionEvaluator<1, dim, Number>::value(*data.field_functions->right_hand_side_velocity,
                                                   q_points,
                                                   time);
        dealii::VectorizedArray<Number> const energy =
          FunctionEvaluator<0, dim, Number>::value(*data.field_functions->right_hand_side_energy,
                                                   q_points,
                                                   time);
        for(unsigned int v = 0; v < n_lanes; ++v)
        {
          values(first_cell + v, q, 0) = density[v];
          for(unsigned int d = 0; d < dim; ++d)
            values(first_cell + v, q, 1 + d) = velocity[d][v];
          values(first_cell + v, q, 1 + dim) = energy[v];
        }
      }
    }

    values.copy_to_device(body_force_kernel.values);
  }

  OperatorDeviceData<dim, Number> const data;

  std::vector<std::shared_ptr<FluxOperatorBase<dim, Number>>> flux_operators;

  Portable::InverseMassOperator<dim, degree, dim + 2, Number> inverse_mass_operator;

  mutable BodyForceKernel<dim, Number> body_force_kernel;
  Portable::CellOperator<dim, degree, dim + 2, Number, BodyForceKernel<dim, Number>>
    body_force_operator;

  mutable VectorType tmp;
};

template<int degree, int dim, typename Number>
std::shared_ptr<OperatorDevice<Number>>
create_operator_device_for_degree(OperatorDeviceData<dim, Number> const & data)
{
  if(data.param->degree == degree)
    return std::make_shared<OperatorDeviceImplementation<dim, degree, Number>>(data);

  if constexpr(degree < Parameters::max_degree_device)
    return create_operator_device_for_degree<degree + 1>(data);

  AssertThrow(false, dealii::ExcMessage("Polynomial degree is not implemented on the device."));
  return nullptr;
}
} // namespace DeviceImplementation

template<int dim, typename Number>
std::shared_ptr<OperatorDevice<Number>>
create_operator_device(OperatorDeviceData<dim, Number> const & data)
{
  return DeviceImplementation::create_operator_device_for_degree<1>(data);
}

} // namespace CompNS
} // namespace ExaDG

#endif /* EXADG_COMPRESSIBLE_NAVIER_STOKES_DEVICE_OPERATOR_DEVICE_TEMPLATES_H_ */
