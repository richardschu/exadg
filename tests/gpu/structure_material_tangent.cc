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
 * Compares the linearized operators of nonlinear elasticity with the material laws evaluated on the
 * device (GPU, or CPU if deal.II is not compiled for a GPU) with the ones that use the maps
 * computed on the CPU, for all material laws and large deformations on a curved mesh with hanging
 * nodes, and on simplices and meshes with several types of cells. The displacement is changed after
 * the setup, i.e. the operators have to be updated.
 */

// C/C++
#include <cmath>
#include <iostream>
#include <memory>
#include <string>

// deal.II
#include <deal.II/base/conditional_ostream.h>
#include <deal.II/base/mpi.h>
#include <deal.II/distributed/tria.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/fe/mapping_q.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/numerics/vector_tools.h>

// ExaDG
#include <exadg/functions_and_boundary_conditions/interpolate.h>
#include <exadg/grid/deformed_cube_manifold.h>
#include <exadg/grid/grid_utilities.h>
#include <exadg/grid/hyper_rectangle.h>
#include <exadg/matrix_free/portable/quadrature_point_operator.h>
#include <exadg/operators/finite_element.h>
#include <exadg/operators/quadrature.h>
#include <exadg/structure/device/material_tangent.h>
#include <exadg/structure/material/library/compressible_neo_hookean.h>
#include <exadg/structure/material/library/incompressible_fibrous_tissue.h>
#include <exadg/structure/material/library/incompressible_neo_hookean.h>
#include <exadg/structure/material/library/st_venant_kirchhoff.h>

namespace ExaDG
{
namespace
{
using namespace Structure;

struct Configuration
{
  std::string  name;
  MaterialType material;
  bool         variable_stiffness  = false;
  bool         spatial_integration = false;
  bool         stable_formulation  = false;
  CacheLevel   cache_level         = CacheLevel::Scalars;
  unsigned int degree              = 2;
  ElementType  element_type        = ElementType::Hypercube;
  // constant Jacobian for simplices
  bool affine = false;
  // second material in a part of the domain
  bool         two_materials   = false;
  MaterialType second_material = MaterialType::CompressibleNeoHookean;
};

template<int dim>
class Stiffness : public dealii::Function<dim>
{
public:
  double
  value(dealii::Point<dim> const & p, unsigned int const) const final
  {
    return 100.0 * (1.0 + 2.0 * p[0] * p[1]);
  }
};

template<int dim>
class Displacement : public dealii::Function<dim>
{
public:
  Displacement(double const amplitude) : dealii::Function<dim>(dim), amplitude(amplitude)
  {
  }

  double
  value(dealii::Point<dim> const & p, unsigned int const component) const final
  {
    // compresses and stretches the fibers
    return amplitude * std::sin(3.0 * p[(component + 1) % dim] + component) *
           std::cos(2.0 * p[component]);
  }

private:
  double const amplitude;
};

template<int dim>
std::shared_ptr<MaterialData>
create_material(MaterialType const material, bool const variable_stiffness)
{
  Type2D const two_dim_type = dim == 2 ? Type2D::PlaneStrain : Type2D::Undefined;

  std::shared_ptr<dealii::Function<dim>> stiffness;
  if(variable_stiffness)
    stiffness = std::make_shared<Stiffness<dim>>();

  if(material == MaterialType::StVenantKirchhoff)
    return std::make_shared<StVenantKirchhoffData<dim>>(
      material, 100.0, 0.3, two_dim_type, stiffness);
  else if(material == MaterialType::CompressibleNeoHookean)
    return std::make_shared<CompressibleNeoHookeanData<dim>>(
      material, 100.0, 200.0, two_dim_type, stiffness);
  else if(material == MaterialType::IncompressibleNeoHookean)
    return std::make_shared<IncompressibleNeoHookeanData<dim>>(
      material, 100.0, 500.0, two_dim_type, stiffness);
  else
    return std::make_shared<IncompressibleFibrousTissueData<dim>>(material,
                                                                  100.0 /* shear modulus */,
                                                                  500.0 /* bulk modulus */,
                                                                  30.0 /* fiber angle */,
                                                                  0.9168 /* H_11 */,
                                                                  0.0759 /* H_22 */,
                                                                  0.0073 /* H_33 */,
                                                                  2000.0 /* k_1 */,
                                                                  2.0 /* k_2 */,
                                                                  1.0 /* fiber switch limit */,
                                                                  nullptr,
                                                                  nullptr,
                                                                  nullptr,
                                                                  nullptr,
                                                                  std::vector<unsigned int>(),
                                                                  0.0 /* point_tolerance */,
                                                                  two_dim_type,
                                                                  stiffness);
}

template<int dim, typename Number>
void
run(Configuration const & config, MPI_Comm const & mpi_comm)
{
  typedef dealii::LinearAlgebra::distributed::Vector<Number> VectorType;

  dealii::ConditionalOStream pcout(std::cout,
                                   dealii::Utilities::MPI::this_mpi_process(mpi_comm) == 0);

  bool const is_hypercube = config.element_type == ElementType::Hypercube;

  GridData grid_data;
  grid_data.element_type = config.element_type;
  grid_data.triangulation_type =
    is_hypercube ? TriangulationType::Distributed : TriangulationType::FullyDistributed;
  grid_data.n_refine_global = config.element_type == ElementType::Mixed ? 0 : 1;

  Grid<dim> grid;
  GridUtilities::create_triangulation<dim>(
    grid,
    mpi_comm,
    grid_data,
    [&](dealii::Triangulation<dim> & tria,
        auto &,
        unsigned int const n_refine_global,
        std::vector<unsigned int> const &) {
      if(is_hypercube)
      {
        dealii::GridGenerator::hyper_cube(tria, 0.0, 1.0, true /* colorize */);
      }
      else
      {
        dealii::Point<dim> p1, p2;
        for(unsigned int d = 0; d < dim; ++d)
          p2[d] = 1.0;
        create_subdivided_hyper_rectangle(
          tria,
          std::vector<unsigned int>(dim, config.element_type == ElementType::Mixed ? 3 : 1),
          p1,
          p2,
          config.element_type,
          true /* colorize */);
      }
      if(is_hypercube)
        apply_deformed_cube_manifold(tria, 0.0, 1.0, 0.08 /* deformation */, 1 /* frequency */);
      tria.refine_global(n_refine_global);
    },
    {});
  dealii::Triangulation<dim> & triangulation = *grid.triangulation;

  // manifolds are not copied to the fully distributed triangulation
  if(not(is_hypercube) and not(config.affine))
    apply_deformed_cube_manifold(
      triangulation, 0.0, 1.0, 0.08 /* deformation */, 1 /* frequency */);

  if(is_hypercube)
  {
    for(auto const & cell : triangulation.active_cell_iterators())
      if(cell->is_locally_owned() and cell->center()[0] > 0.5 and cell->center()[1] > 0.5)
        cell->set_refine_flag();
    triangulation.execute_coarsening_and_refinement();
  }
  for(auto const & cell : triangulation.active_cell_iterators())
    cell->set_material_id(config.two_materials and cell->center()[dim - 1] > 0.5 ? 1 : 0);

  // The displacement of the mesh for spatial integration has the same degree as the mapping.
  std::shared_ptr<dealii::Mapping<dim>> mapping;
  GridUtilities::create_mapping(mapping, config.element_type, config.affine ? 1 : config.degree);

  auto const fe =
    create_finite_element<dim>(config.element_type, false /* is_dg */, dim, config.degree);
  dealii::DoFHandler<dim> dof_handler(triangulation);
  distribute_dofs(dof_handler, *fe);

  dealii::IndexSet const relevant_dofs =
    dealii::DoFTools::extract_locally_relevant_dofs(dof_handler);
  dealii::AffineConstraints<Number> hanging_nodes(dof_handler.locally_owned_dofs(), relevant_dofs);
  dealii::DoFTools::make_hanging_node_constraints(dof_handler, hanging_nodes);
  dealii::AffineConstraints<Number> constraints(hanging_nodes);
  hanging_nodes.close();
  dealii::DoFTools::make_zero_boundary_constraints(dof_handler, 0, constraints);
  constraints.close();

  typename dealii::MatrixFree<dim, Number>::AdditionalData additional_data;
  MappingFlags const flags              = ElasticityOperatorBase<dim, Number>::get_mapping_flags();
  additional_data.tasks_parallel_scheme = dealii::MatrixFree<dim, Number>::AdditionalData::none;
  additional_data.mapping_update_flags  = flags.cells;
  additional_data.mapping_update_flags_boundary_faces = flags.boundary_faces;
  if(config.two_materials)
  {
    additional_data.cell_vectorization_category.resize(triangulation.n_active_cells());
    for(auto const & cell : triangulation.active_cell_iterators())
      if(cell->is_locally_owned())
        additional_data.cell_vectorization_category[cell->active_cell_index()] =
          cell->material_id();
    additional_data.cell_vectorization_categories_strict = true;
  }

  dealii::MatrixFree<dim, Number> matrix_free;
  matrix_free.reinit(*mapping,
                     std::vector<dealii::DoFHandler<dim> const *>{&dof_handler, &dof_handler},
                     std::vector<dealii::AffineConstraints<Number> const *>{&constraints,
                                                                            &hanging_nodes},
                     std::vector<dealii::hp::QCollection<dim>>{
                       *create_quadrature<dim>(config.element_type, config.degree + 1)},
                     additional_data);

  auto const zero = std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim);

  auto const boundary_descriptor = std::make_shared<BoundaryDescriptor<dim>>();
  boundary_descriptor->dirichlet_bc.emplace(0, zero);
  for(dealii::types::boundary_id id = 1; id < 2 * dim; ++id)
    boundary_descriptor->neumann_bc.emplace(id, zero);

  auto const materials = std::make_shared<MaterialDescriptor>();
  materials->emplace(0, create_material<dim>(config.material, config.variable_stiffness));
  if(config.two_materials)
    materials->emplace(1, create_material<dim>(config.second_material, false));

  OperatorData<dim> data;
  data.dof_index               = 0;
  data.dof_index_inhomogeneous = 1;
  data.quad_index              = 0;
  data.bc                      = boundary_descriptor;
  data.material_descriptor     = materials;
  data.problem_type            = ProblemType::Unsteady;
  data.unsteady                = true;
  data.density                 = 2.0;
  data.large_deformation       = true;
  data.spatial_integration     = config.spatial_integration;
  data.stable_formulation      = config.stable_formulation;
  data.cache_level             = config.cache_level;
  data.mapping_degree          = config.degree;

  NonLinearOperator<dim, Number> operator_host;
  operator_host.initialize(matrix_free, constraints, data, false /* assemble_matrix */);
  if(config.spatial_integration)
    operator_host.set_mapping_undeformed(mapping);

  auto const evaluator = create_material_tangent_evaluator<dim, Number>(operator_host);

  auto const operator_maps =
    Portable::create_quadrature_point_operator<dim, dim, Number>(operator_host);
  auto const operator_device =
    Portable::create_quadrature_point_operator<dim, dim, Number>(operator_host, evaluator);

  Portable::VectorDevice<Number> src, dst_maps, dst_device;
  operator_maps->initialize_dof_vector(src);
  operator_maps->initialize_dof_vector(dst_maps);
  operator_maps->initialize_dof_vector(dst_device);

  VectorType src_host, displacement;
  matrix_free.initialize_dof_vector(src_host, 0);
  matrix_free.initialize_dof_vector(displacement, 1);
  for(unsigned int i = 0; i < src_host.locally_owned_size(); ++i)
    src_host.local_element(i) =
      std::sin(1.0 + 3.0 * double(src_host.get_partitioner()->local_to_global(i)));
  operator_maps->get_group_partitioner().copy_to_device(src, src_host);

  double const tolerance = std::is_same_v<Number, float> ? 1.0e-4 : 1.0e-7;

  double difference = 0.0, difference_diagonal = 0.0;
  for(double const amplitude : {0.05, 0.12})
  {
    Utilities::interpolate(*mapping, dof_handler, Displacement<dim>(amplitude), displacement);
    hanging_nodes.distribute(displacement);

    AssertThrow(operator_host.valid_deformation(displacement),
                dealii::ExcMessage("The displacement is too large."));

    operator_host.set_scaling_factor_mass_operator(1000.0 * amplitude);
    operator_host.set_solution_linearization(displacement, true, true, true);

    for(auto const & op : {operator_maps, operator_device})
    {
      op->update();
      op->calculate_inverse_diagonal();
    }

    operator_maps->vmult(dst_maps, src);
    operator_device->vmult(dst_device, src);

    double const norm = dst_maps.l2_norm();
    dst_device -= dst_maps;
    difference = std::max(difference, double(dst_device.l2_norm()) / norm);

    dst_maps   = operator_maps->get_inverse_diagonal()->get_vector();
    dst_device = operator_device->get_inverse_diagonal()->get_vector();

    double const norm_diagonal = dst_maps.l2_norm();
    dst_device -= dst_maps;
    difference_diagonal =
      std::max(difference_diagonal, double(dst_device.l2_norm()) / norm_diagonal);
  }

  if(std::getenv("VERBOSE") != nullptr)
  {
    unsigned int n_curved = 0;
    for(unsigned int batch = 0; batch < matrix_free.n_cell_batches(); ++batch)
      n_curved += matrix_free.get_mapping_info().get_cell_type(batch) >
                  dealii::internal::MatrixFreeFunctions::affine;
    pcout << "    curved cell batches: " << n_curved << " of " << matrix_free.n_cell_batches()
          << std::endl;
    pcout << "    differences " << difference << ", " << difference_diagonal << std::endl;
  }

  pcout << "  " << config.name << (std::is_same_v<Number, float> ? ", float" : ", double") << ": "
        << (evaluator != nullptr ? "" : "NOT IMPLEMENTED, ") << "vmult "
        << (difference < tolerance ? "OK" : "FAILED") << ", diagonal "
        << (difference_diagonal < tolerance ? "OK" : "FAILED") << std::endl;
}

template<int dim>
void
run_all(MPI_Comm const & mpi_comm)
{
  dealii::ConditionalOStream pcout(std::cout,
                                   dealii::Utilities::MPI::this_mpi_process(mpi_comm) == 0);
  pcout << "dim = " << dim << std::endl;

  std::vector<Configuration> configurations;
  for(auto const & [material, name] :
      {std::make_pair(MaterialType::StVenantKirchhoff, "St. Venant-Kirchhoff"),
       std::make_pair(MaterialType::CompressibleNeoHookean, "compressible neo-Hookean"),
       std::make_pair(MaterialType::IncompressibleNeoHookean, "incompressible neo-Hookean"),
       std::make_pair(MaterialType::IncompressibleFibrousTissue, "fibrous tissue")})
  {
    if(material == MaterialType::IncompressibleFibrousTissue and dim != 3)
      continue;

    Configuration const base{name, material};
    configurations.push_back(base);

    Configuration variable      = base;
    variable.name               = base.name + ", variable stiffness";
    variable.variable_stiffness = true;
    variable.stable_formulation = true;
    // not implemented on the CPU for the St. Venant-Kirchhoff material
    if(material != MaterialType::StVenantKirchhoff)
      variable.cache_level = CacheLevel::ScalarsAndTensors;
    configurations.push_back(variable);

    if(material == MaterialType::StVenantKirchhoff)
      continue;

    // the maps are not stored in a factorized form
    Configuration combination   = base;
    combination.name            = base.name + " and St. Venant-Kirchhoff";
    combination.two_materials   = true;
    combination.second_material = MaterialType::StVenantKirchhoff;
    configurations.push_back(combination);

    Configuration spatial       = base;
    spatial.name                = base.name + ", spatial integration, degree 3";
    spatial.spatial_integration = true;
    spatial.degree              = 3;
    configurations.push_back(spatial);

    Configuration two_materials = base;
    two_materials.name          = base.name + ", two materials";
    two_materials.two_materials = true;
    configurations.push_back(two_materials);
  }

  // The maps are the same in all quadrature points on affine simplices with linear shape functions.
  std::vector<Configuration> const configurations_hypercube = configurations;
  for(auto const & [element_type, name] : {std::make_pair(ElementType::Simplex, "simplices"),
                                           std::make_pair(ElementType::Mixed, "mixed mesh")})
    for(auto config : configurations_hypercube)
    {
      if(config.spatial_integration)
        continue;
      // dealii::MatrixFree does not support categories for several types of cells
      if(config.two_materials and element_type == ElementType::Mixed)
        continue;

      config.element_type    = element_type;
      std::string const base = std::string(name) + ", " + config.name;

      for(bool const affine : {false, true})
        for(unsigned int degree = 1; degree <= 2; ++degree)
        {
          // short test
          if(affine != (degree == 1))
            continue;

          config.affine = affine;
          config.degree = degree;
          config.name   = base + ", degree " + std::to_string(degree);
          configurations.push_back(config);
        }
    }

  for(auto const & config : configurations)
  {
    run<dim, double>(config, mpi_comm);
    run<dim, float>(config, mpi_comm);
  }
}
} // namespace
} // namespace ExaDG

int
main(int argc, char ** argv)
{
  try
  {
    dealii::Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);

    ExaDG::run_all<2>(MPI_COMM_WORLD);
    ExaDG::run_all<3>(MPI_COMM_WORLD);
  }
  catch(std::exception const & exception)
  {
    std::cerr << exception.what() << std::endl;
    return 1;
  }

  return 0;
}
