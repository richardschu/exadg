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

/*
 * The Schwarz preconditioners on the device (GPU, or CPU if deal.II is not
 * compiled for a GPU), see Portable::create_patch_preconditioner(), give the
 * results of SchwarzPreconditioner with VertexPatchSolver::Direct on the CPU:
 * cell patches and vertex patches, additive and multiplicative, symmetric and
 * non-symmetric operators, hypercubes and simplices, hanging nodes, and
 * update() after a change of the operator. Both use the same operator.
 */

#include "vertex_patch_test_utilities.h"

#include <exadg/solvers_and_preconditioners/portable/patch_preconditioner.h>
#include <exadg/solvers_and_preconditioners/preconditioners/schwarz_preconditioner.h>

using namespace ExaDG;
using namespace ExaDG::VertexPatchTest;

/*
 * Applies an operator on the CPU to vectors on the device.
 */
template<typename Operator>
class HostOperator : public Portable::OperatorBase<typename Operator::value_type>
{
public:
  typedef typename Operator::value_type  Number;
  typedef Portable::VectorDevice<Number> VectorType;

  HostOperator(Operator const & host_operator)
    : host_operator(host_operator),
      partitioner(host_operator.get_matrix_free().get_dof_handler(host_operator.get_dof_index()))
  {
    host_operator.initialize_dof_vector(src_host);
    host_operator.initialize_dof_vector(dst_host);
  }

  Portable::GroupPartitioner const &
  get_group_partitioner() const final
  {
    return partitioner;
  }

  void
  vmult(VectorType & dst, VectorType const & src) const final
  {
    partitioner.copy_to_host(src_host, src);
    host_operator.vmult(dst_host, src_host);
    partitioner.copy_to_device(dst, dst_host);
  }

  dealii::types::global_dof_index
  m() const final
  {
    return host_operator.m();
  }

  void
  calculate_inverse_diagonal() final
  {
    AssertThrow(false, dealii::ExcNotImplemented());
  }

private:
  Operator const & host_operator;

  Portable::GroupPartitioner const partitioner;

  mutable Portable::VectorHost<Number> src_host, dst_host;
};

/*
 * `change_operator(factor)` scales the mass term of the operator; an empty
 * function skips the check after update().
 */
template<typename Operator>
void
compare(Operator const &                    op,
        std::string const &                 name,
        std::function<void(double)> const & change_operator,
        dealii::ConditionalOStream const &  pcout)
{
  typedef typename Operator::value_type Number;
  static unsigned int const             dim = Operator::dimension;

  double const tolerance = std::is_same_v<Number, double> ? 1.e-10 : 1.e-3;

  auto const device_operator = std::make_shared<HostOperator<Operator>>(op);

  Portable::VectorHost<Number> src, dst, reference;
  op.initialize_dof_vector(src);
  op.initialize_dof_vector(dst);
  op.initialize_dof_vector(reference);
  fill_random(src, dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) + 1);

  Portable::VectorDevice<Number> src_device, dst_device;
  device_operator->initialize_dof_vector(src_device);
  device_operator->initialize_dof_vector(dst_device);
  device_operator->get_group_partitioner().copy_to_device(src_device, src);

  auto const test_variant = [&](PreconditionerSmoother const type,
                                VertexPatchCombination const combination,
                                std::string const &          name_variant) {
    VertexPatchData data;
    data.combination = combination;

    SchwarzPreconditioner<Operator> host(op,
                                         true,
                                         type == PreconditionerSmoother::VertexPatch ?
                                           Schwarz::PatchType::Vertex :
                                           Schwarz::PatchType::Cell,
                                         data,
                                         "");

    auto const device = Portable::create_patch_preconditioner<dim, Number>(
      device_operator, op.get_matrix_free(), op.get_dof_index(), type, data);
    device->update();

    double     error         = 0.0;
    auto const compute_error = [&]() {
      host.vmult(reference, src);
      device->vmult(dst_device, src_device);
      device_operator->get_group_partitioner().copy_to_host(dst, dst_device);
      dst -= reference;
      error = std::max(error, double(dst.l2_norm() / reference.l2_norm()));
    };

    compute_error();
    if(change_operator)
    {
      change_operator(5.0);
      host.update();
      device->update();
      compute_error();
      change_operator(1.0);
    }

    pcout << "    " << name_variant << ": " << check(error, tolerance) << std::endl;
  };

  pcout << "  " << name << std::endl;
  test_variant(PreconditionerSmoother::BlockJacobi, VertexPatchCombination::Additive, "cells");
  test_variant(PreconditionerSmoother::VertexPatch,
               VertexPatchCombination::Additive,
               "vertex patches, additive");
  test_variant(PreconditionerSmoother::VertexPatch,
               VertexPatchCombination::Multiplicative,
               "vertex patches, multiplicative");
  test_variant(PreconditionerSmoother::VertexPatch,
               VertexPatchCombination::SymmetricMultiplicative,
               "vertex patches, symmetric multiplicative");
}

template<int dim, typename Number>
void
test(MeshType const     mesh_type,
     unsigned int const n_refinements,
     unsigned int const degree,
     ElementType const  element_type = ElementType::Hypercube)
{
  dealii::ConditionalOStream pcout(std::cout,
                                   dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0);

  unsigned int const active_level = dealii::numbers::invalid_unsigned_int;

  {
    Setup<dim, Number> const setup(
      mesh_type, n_refinements, degree, 1, active_level, false, element_type);
    pcout << to_string(mesh_type) << (std::is_same_v<Number, double> ? " (double): " : " (float): ")
          << setup.describe() << std::endl;

    auto const op = create_convection_diffusion_operator<dim, Number>(setup);
    compare(
      *op,
      "ConvectionDiffusion",
      [&](double const factor) { op->set_scaling_factor_mass_operator(factor); },
      pcout);
  }

  {
    Setup<dim, Number> const setup(
      mesh_type, n_refinements, degree - 1, dim, active_level, false, element_type);
    pcout << to_string(mesh_type) << (std::is_same_v<Number, double> ? " (double): " : " (float): ")
          << setup.describe() << std::endl;

    auto const op = create_grad_div_stokes_operator<dim, Number>(setup, 1.0);
    compare(*op, "Stokes with grad-div term", std::function<void(double)>(), pcout);
  }

  pcout << std::endl;
}

int
main(int argc, char * argv[])
{
  try
  {
    dealii::Utilities::MPI::MPI_InitFinalize mpi_initialization(argc, argv, 1);

    test<2, double>(MeshType::Deformed, 1, 3);
    test<2, float>(MeshType::Deformed, 1, 3);
    test<2, double>(MeshType::LocallyRefined, 1, 2);
    test<3, double>(MeshType::Deformed, 0, 2);
    test<3, double>(MeshType::LocallyRefined, 0, 2);
    test<3, float>(MeshType::Cartesian, 0, 2);

    test<2, double>(MeshType::Deformed, 1, 3, ElementType::Simplex);
    test<3, double>(MeshType::NonStandardOrientation, 0, 2, ElementType::Simplex);
    test<3, float>(MeshType::NonStandardOrientation, 0, 2, ElementType::Simplex);
  }
  catch(std::exception & exc)
  {
    std::cerr << "Exception on processing: " << std::endl << exc.what() << std::endl;
    return 1;
  }

  return 0;
}
