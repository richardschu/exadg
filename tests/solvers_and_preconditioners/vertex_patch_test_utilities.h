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
 * Common setup of the vertex patch and block Jacobi unit tests: meshes,
 * MatrixFree, a Laplace operator (1 or dim components), a non-symmetric
 * convection-diffusion operator, a Stokes-type momentum operator with a
 * grad-div term, and the reference R_P A R_P^T of the vertex patch operator
 * from the assembled patch matrices.
 */

#ifndef EXADG_TESTS_VERTEX_PATCH_TEST_UTILITIES_H_
#define EXADG_TESTS_VERTEX_PATCH_TEST_UTILITIES_H_

// C/C++
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <vector>

// deal.II
#include <deal.II/base/conditional_ostream.h>
#include <deal.II/base/function.h>
#include <deal.II/base/mpi.h>
#include <deal.II/base/partitioner.h>
#include <deal.II/distributed/fully_distributed_tria.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/fe/fe_simplex_p.h>
#include <deal.II/fe/mapping_fe.h>
#include <deal.II/fe/mapping_q.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_tools.h>
#include <deal.II/grid/tria_description.h>
#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/la_parallel_block_vector.h>
#include <deal.II/lac/la_parallel_vector.h>
#include <deal.II/matrix_free/matrix_free.h>

// ExaDG
#include <exadg/convection_diffusion/spatial_discretization/operators/combined_operator.h>
#include <exadg/incompressible_navier_stokes/spatial_discretization/operators/grad_div_operator.h>
#include <exadg/incompressible_navier_stokes/spatial_discretization/operators/momentum_operator.h>
#include <exadg/matrix_free/categorization.h>
#include <exadg/matrix_free/matrix_free_data.h>
#include <exadg/operators/finite_element.h>
#include <exadg/operators/mass_operator.h>
#include <exadg/operators/quadrature.h>
#include <exadg/poisson/spatial_discretization/laplace_operator.h>
#include <exadg/solvers_and_preconditioners/preconditioners/schwarz/patch_layout.h>

namespace ExaDG
{
namespace VertexPatchTest
{
enum class MeshType
{
  Cartesian,
  Sheared,
  Deformed,
  NonStandardOrientation,
  LocallyRefined
};

inline std::string
to_string(MeshType const mesh_type)
{
  switch(mesh_type)
  {
    case MeshType::Cartesian:
      return "Cartesian";
    case MeshType::Sheared:
      return "Sheared";
    case MeshType::Deformed:
      return "Deformed";
    case MeshType::NonStandardOrientation:
      return "NonStandardOrientation";
    case MeshType::LocallyRefined:
      return "LocallyRefined";
  }
  return "";
}

/*
 * Boundary id 1 (Neumann) on the faces at the largest x coordinate, boundary
 * id 0 (Dirichlet) elsewhere.
 */
template<int dim>
void
set_boundary_ids(dealii::Triangulation<dim> & tria)
{
  double x_max = -1e10;
  for(auto const & cell : tria.cell_iterators_on_level(0))
    for(unsigned int const v : cell->vertex_indices())
      x_max = std::max(x_max, cell->vertex(v)[0]);

  for(auto const & cell : tria.cell_iterators_on_level(0))
    for(unsigned int const f : cell->face_indices())
      if(cell->face(f)->at_boundary())
        cell->face(f)->set_boundary_id(std::abs(cell->face(f)->center()[0] - x_max) < 1e-10 ? 1 :
                                                                                              0);
}

/*
 * Replaces the coarse simplex mesh `tria` by the same mesh with the vertices
 * of each cell reordered by an even permutation (which keeps the sign of the
 * volume), chosen by the cell index, so that faces get non-default
 * orientations.
 */
template<int dim>
void
reorder_simplex_vertices(dealii::Triangulation<dim> & tria)
{
  // even permutations of the vertices of a triangle / tetrahedron
  std::vector<std::vector<unsigned int>> permutations;
  if constexpr(dim == 2)
    permutations = {{0, 1, 2}, {1, 2, 0}, {2, 0, 1}};
  else
    permutations = {{0, 1, 2, 3},
                    {0, 2, 3, 1},
                    {0, 3, 1, 2},
                    {1, 0, 3, 2},
                    {1, 2, 0, 3},
                    {1, 3, 2, 0},
                    {2, 0, 1, 3},
                    {2, 1, 3, 0},
                    {2, 3, 0, 1},
                    {3, 0, 2, 1},
                    {3, 1, 0, 2},
                    {3, 2, 1, 0}};

  std::vector<dealii::CellData<dim>> cells;
  for(auto const & cell : tria.cell_iterators_on_level(0))
  {
    auto const & permutation = permutations[cell->index() % permutations.size()];

    dealii::CellData<dim> cell_data(dim + 1);
    for(unsigned int v = 0; v < dim + 1; ++v)
      cell_data.vertices[v] = cell->vertex_index(permutation[v]);
    cells.push_back(cell_data);
  }

  std::vector<dealii::Point<dim>> const vertices = tria.get_vertices();

  tria.clear();
  tria.create_triangulation(vertices, cells, dealii::SubCellData());
}

/*
 * Hypercubes:
 * - Cartesian, Sheared and Deformed: [-1,1]^dim with 2^dim coarse cells.
 *   Sheared maps the mesh by an affine map (parallelograms /
 *   parallelepipeds, affine cells). Deformed moves the interior vertices by
 *   a smooth function, which gives non-affine cells.
 * - NonStandardOrientation:
 *   dealii::GridGenerator::non_standard_orientation_mesh (2d: rotated middle
 *   square, 3d: face with flipped orientation, flip and rotation).
 * - LocallyRefined: like Deformed, with one more refinement of the cells with
 *   negative coordinates, i.e. with hanging nodes.
 * Simplices: the 2^dim cubes of [-1,1]^dim split into simplices. Deformed
 * moves the vertices as for hypercubes (cells stay affine with a linear
 * mapping). NonStandardOrientation reorders the vertices of each coarse
 * cell, see reorder_simplex_vertices().
 */
template<int dim>
void
create_mesh(dealii::Triangulation<dim> & tria,
            MeshType const               mesh_type,
            unsigned int const           n_refinements,
            ElementType const            element_type = ElementType::Hypercube)
{
  if(element_type == ElementType::Simplex)
  {
    dealii::GridGenerator::subdivided_hyper_cube_with_simplices(tria, 2, -1.0, 1.0);
    if(mesh_type == MeshType::NonStandardOrientation)
      reorder_simplex_vertices(tria);
  }
  else if(mesh_type == MeshType::NonStandardOrientation)
  {
    if constexpr(dim == 2)
      dealii::GridGenerator::non_standard_orientation_mesh(tria, 1);
    else
      dealii::GridGenerator::non_standard_orientation_mesh(tria, false, true, true, false);
  }
  else
  {
    dealii::GridGenerator::subdivided_hyper_cube(tria, 2, -1.0, 1.0);
  }

  set_boundary_ids(tria);
  tria.refine_global(n_refinements);

  if(mesh_type == MeshType::LocallyRefined)
  {
    for(auto const & cell : tria.active_cell_iterators())
    {
      bool refine = true;
      for(unsigned int d = 0; d < dim; ++d)
        refine = refine and cell->center()[d] < 0.0;
      if(refine)
        cell->set_refine_flag();
    }
    tria.execute_coarsening_and_refinement();
  }

  if(mesh_type == MeshType::Sheared)
  {
    dealii::GridTools::transform(
      [](dealii::Point<dim> const & p) {
        dealii::Point<dim> q = p;
        for(unsigned int d = 0; d < dim; ++d)
          q[d] += 0.4 * p[(d + 1) % dim] - 0.1 * d * p[d];
        return q;
      },
      tria);
  }
  else if(mesh_type == MeshType::Deformed or mesh_type == MeshType::LocallyRefined)
  {
    dealii::GridTools::transform(
      [](dealii::Point<dim> const & p) {
        double bubble = 1.0;
        for(unsigned int d = 0; d < dim; ++d)
          bubble *= std::cos(0.5 * dealii::numbers::PI * p[d]);
        dealii::Point<dim> q = p;
        for(unsigned int d = 0; d < dim; ++d)
          q[d] += 0.08 * bubble * std::sin(dealii::numbers::PI * (p[(d + 1) % dim] + 0.3 * d));
        return q;
      },
      tria);
  }
}

/*
 * DG discretization of degree `degree` with `n_components` components on a
 * fully distributed mesh (created from a serial mesh, which keeps the cell
 * orientations of create_mesh()), MatrixFree on the active mesh or on a
 * multigrid level. Multigrid levels for hypercubes only (ExaDG's h-multigrid
 * for simplices uses separate coarse triangulations).
 */
template<int dim, typename Number>
class Setup
{
public:
  Setup(MeshType const     mesh_type,
        unsigned int const n_refinements,
        unsigned int const degree,
        unsigned int const n_components,
        unsigned int const level            = dealii::numbers::invalid_unsigned_int,
        bool const         cell_based_loops = false,
        ElementType const  element_type     = ElementType::Hypercube)
    : tria(MPI_COMM_WORLD),
      element_type(element_type),
      level(level),
      cell_based_loops(cell_based_loops)
  {
    bool const is_simplex = (element_type == ElementType::Simplex);
    AssertThrow(not is_simplex or level == dealii::numbers::invalid_unsigned_int,
                dealii::ExcMessage("Multigrid levels are only set up for hypercubes."));

    {
      dealii::Triangulation<dim> serial_tria(
        is_simplex ? dealii::Triangulation<dim>::none :
                     dealii::Triangulation<dim>::limit_level_difference_at_vertices);
      create_mesh(serial_tria, mesh_type, n_refinements, element_type);

      // simplices: the active cells become the coarse cells, so that the
      // fully distributed triangulation has exactly the cells of serial_tria,
      // also for MeshType::Deformed (vertices moved after the refinement)
      if(is_simplex)
      {
        dealii::Triangulation<dim> refined_tria;
        refined_tria.copy_triangulation(serial_tria);
        serial_tria.clear();
        dealii::GridGenerator::flatten_triangulation(refined_tria, serial_tria);
      }

      dealii::GridTools::partition_triangulation_zorder(
        dealii::Utilities::MPI::n_mpi_processes(MPI_COMM_WORLD), serial_tria);
      if(not is_simplex)
        dealii::GridTools::partition_multigrid_levels(serial_tria);
      tria.create_triangulation(
        dealii::TriangulationDescription::Utilities::create_description_from_triangulation(
          serial_tria,
          MPI_COMM_WORLD,
          is_simplex ? dealii::TriangulationDescription::Settings::default_setting :
                       dealii::TriangulationDescription::Settings::construct_multigrid_hierarchy));
    }

    if(is_simplex)
      mapping = std::make_shared<dealii::MappingFE<dim>>(dealii::FE_SimplexP<dim>(1));
    else
      mapping = std::make_shared<dealii::MappingQ<dim>>(1);

    fe = create_finite_element<dim>(element_type, true, n_components, degree);
    dof_handler.reinit(tria);
    distribute_dofs(dof_handler, *fe);
    if(not is_simplex)
      dof_handler.distribute_mg_dofs();

    constraints.close();

    MatrixFreeData<dim, Number> matrix_free_data;
    matrix_free_data.append_mapping_flags(
      Poisson::Operators::LaplaceKernel<dim, Number, 1>::get_mapping_flags(true, true));
    matrix_free_data.append_mapping_flags(MassKernel<dim, Number>::get_mapping_flags());
    matrix_free_data.append_mapping_flags(
      ConvDiff::Operators::ConvectiveKernel<dim, Number>::get_mapping_flags());
    matrix_free_data.append_mapping_flags(
      ConvDiff::Operators::DiffusiveKernel<dim, Number>::get_mapping_flags(true, true));
    matrix_free_data.append_mapping_flags(
      IncNS::Operators::ViscousKernel<dim, Number>::get_mapping_flags(true, true));
    matrix_free_data.append_mapping_flags(
      IncNS::Operators::GradDivKernel<dim, Number>::get_mapping_flags());

    matrix_free_data.insert_dof_handler(&dof_handler, "dof");
    matrix_free_data.insert_constraint(&constraints, "dof");
    matrix_free_data.insert_quadrature(*create_quadrature<dim>(element_type, degree + 1), "quad");

    matrix_free_data.data.mg_level = level;
    if(cell_based_loops)
      Categorization::do_cell_based_loops(tria, matrix_free_data.data, level);

    matrix_free.reinit(*mapping,
                       matrix_free_data.get_dof_handler_vector(),
                       matrix_free_data.get_constraint_vector(),
                       matrix_free_data.get_quadrature_vector(),
                       matrix_free_data.data);
  }

  std::string
  describe() const
  {
    std::ostringstream str;
    str << (element_type == ElementType::Simplex ? "simplex, " : "") << "dim = " << dim
        << ", components = " << fe->n_components() << ", degree = " << (*fe)[0].degree
        << ", cells = " << tria.n_global_active_cells() << ", dofs = "
        << (level == dealii::numbers::invalid_unsigned_int ? dof_handler.n_dofs() :
                                                             dof_handler.n_dofs(level));
    if(level != dealii::numbers::invalid_unsigned_int)
      str << ", multigrid level " << level;
    return str.str();
  }

  dealii::parallel::fullydistributed::Triangulation<dim> tria;
  ElementType const                                      element_type;
  std::shared_ptr<dealii::Mapping<dim>>                  mapping;
  std::shared_ptr<dealii::hp::FECollection<dim>>         fe;
  dealii::DoFHandler<dim>                                dof_handler;
  dealii::AffineConstraints<Number>                      constraints;
  dealii::MatrixFree<dim, Number>                        matrix_free;
  unsigned int const                                     level;
  bool const                                             cell_based_loops;
};

/*
 * Interior penalty Laplace operator, Dirichlet on boundary id 0 and Neumann
 * on boundary id 1. `base_data` sets the solver-related options of
 * OperatorBaseData (cell based loops, block Jacobi).
 */
template<int dim, typename Number, int n_components>
std::shared_ptr<Poisson::LaplaceOperator<dim, Number, n_components>>
create_laplace_operator(Setup<dim, Number> const & setup,
                        OperatorBaseData const &   base_data = OperatorBaseData())
{
  static unsigned int const rank = (n_components == 1) ? 0 : 1;

  auto bc = std::make_shared<Poisson::BoundaryDescriptor<rank, dim>>();
  bc->dirichlet_bc.insert(
    {0, std::make_shared<dealii::Functions::ZeroFunction<dim>>(n_components)});
  bc->neumann_bc.insert({1, std::make_shared<dealii::Functions::ZeroFunction<dim>>(n_components)});

  Poisson::LaplaceOperatorData<rank, dim> data;
  static_cast<OperatorBaseData &>(data) = base_data;
  data.dof_index                        = 0;
  data.quad_index                       = 0;
  data.bc                               = bc;
  data.kernel_data.IP_factor            = 1.0;
  AssertThrow(setup.cell_based_loops or not data.use_cell_based_face_loops,
              dealii::ExcMessage("Cell based loops require a Setup with cell based loops."));

  auto op = std::make_shared<Poisson::LaplaceOperator<dim, Number, n_components>>();
  op->initialize(setup.matrix_free, setup.constraints, data, false /* assemble_matrix */);
  return op;
}

/*
 * Mass + convection (Lax-Friedrichs flux, constant velocity) + interior
 * penalty diffusion: a non-symmetric operator. Outflow (Neumann) at the
 * largest x coordinate. The type Operator is ConvDiff::CombinedOperator or
 * derived from it.
 */
template<int dim, typename Number, typename Operator = ConvDiff::CombinedOperator<dim, Number>>
std::shared_ptr<Operator>
create_convection_diffusion_operator(Setup<dim, Number> const & setup,
                                     OperatorBaseData const &   base_data   = OperatorBaseData(),
                                     double const               diffusivity = 0.5)
{
  auto bc = std::make_shared<ConvDiff::BoundaryDescriptor<dim>>();
  bc->dirichlet_bc.insert({0, std::make_shared<dealii::Functions::ZeroFunction<dim>>(1)});
  bc->neumann_bc.insert({1, std::make_shared<dealii::Functions::ZeroFunction<dim>>(1)});

  dealii::Vector<double> velocity(dim);
  for(unsigned int d = 0; d < dim; ++d)
    velocity[d] = 2.0 / (d + 1.0);

  ConvDiff::CombinedOperatorData<dim> data;
  static_cast<OperatorBaseData &>(data) = base_data;
  data.dof_index                        = 0;
  data.quad_index                       = 0;
  data.bc                               = bc;
  AssertThrow(setup.cell_based_loops or not data.use_cell_based_face_loops,
              dealii::ExcMessage("Cell based loops require a Setup with cell based loops."));
  data.unsteady_problem   = true;
  data.convective_problem = true;
  data.diffusive_problem  = true;
  data.convective_kernel_data.formulation =
    ConvDiff::FormulationConvectiveTerm::DivergenceFormulation;
  data.convective_kernel_data.velocity_type = ConvDiff::TypeVelocityField::Function;
  data.convective_kernel_data.velocity =
    std::make_shared<dealii::Functions::ConstantFunction<dim>>(velocity);
  data.convective_kernel_data.numerical_flux_formulation =
    ConvDiff::NumericalFluxConvectiveOperator::LaxFriedrichsFlux;
  data.diffusive_kernel_data.IP_factor   = 1.0;
  data.diffusive_kernel_data.diffusivity = diffusivity;

  auto op = std::make_shared<Operator>();
  op->initialize(setup.matrix_free, setup.constraints, data);
  op->set_scaling_factor_mass_operator(1.0);
  return op;
}

/*
 * Velocity block of a Stokes problem with augmented Lagrangian grad-div
 * term: viscous term (Laplace formulation, interior penalty, viscosity 1)
 * plus gamma times the DG grad-div operator (GradDivKernel), i.e., the
 * vertex patch problems of the Kovasznay augmented Lagrangian preconditioner
 * without convection. Dirichlet on boundary id 0, Neumann on boundary id 1
 * (Dirichlet if `neumann` is false). Requires a Setup with dim components.
 */
template<int dim, typename Number>
std::shared_ptr<IncNS::MomentumOperator<dim, Number>>
create_grad_div_stokes_operator(Setup<dim, Number> const & setup,
                                double const               gamma,
                                OperatorBaseData const &   base_data = OperatorBaseData(),
                                bool const                 neumann   = true)
{
  AssertThrow(setup.fe->n_components() == dim,
              dealii::ExcMessage("The Stokes operator requires dim components."));

  auto bc = std::make_shared<IncNS::BoundaryDescriptorU<dim>>();
  bc->dirichlet_bc.insert({0, std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim)});
  if(neumann)
    bc->neumann_bc.insert({1, std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim)});
  else
    bc->dirichlet_bc.insert({1, std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim)});

  IncNS::MomentumOperatorData<dim> data;
  static_cast<OperatorBaseData &>(data) = base_data;
  data.dof_index                        = 0;
  data.quad_index                       = 0;
  data.bc                               = bc;
  AssertThrow(setup.cell_based_loops or not data.use_cell_based_face_loops,
              dealii::ExcMessage("Cell based loops require a Setup with cell based loops."));
  data.viscous_problem               = true;
  data.viscous_kernel_data.IP_factor = 1.0;
  data.viscous_kernel_data.viscosity = 1.0;
  data.viscous_kernel_data.formulation_viscous_term =
    IncNS::FormulationViscousTerm::LaplaceFormulation;
  data.viscous_kernel_data.IP_formulation = IncNS::InteriorPenaltyFormulation::SIPG;
  data.grad_div_problem                   = true;
  data.grad_div_kernel_data.gamma         = gamma;

  auto op = std::make_shared<IncNS::MomentumOperator<dim, Number>>();
  op->initialize(setup.matrix_free, setup.constraints, data, *setup.mapping);
  return op;
}

template<typename VectorType>
void
fill_random(VectorType & vector, unsigned int const seed)
{
  std::mt19937                           generator(seed);
  std::uniform_real_distribution<double> distribution(-1.0, 1.0);
  for(unsigned int i = 0; i < vector.locally_owned_size(); ++i)
    vector.local_element(i) = distribution(generator);
}

/*
 * Reference for the patch operator: the dense patch matrices R_P A R_P^T of
 * the patches treated by this process, cut out of the assembled operator.
 * The patches are given as lists of cells and copy indices, either
 * - vertex patches collected here independently of Schwarz::PatchLayout
 *   (patch of a vertex = all cells around the vertex, copy = vertex index in
 *   the cell, treated by the owner of the cell with the smallest CellId),
 * - cell patches (each locally owned cell, copy 0), or
 * - the cells of the locally owned patches of a Schwarz::PatchLayout.
 */
template<int dim>
class PatchReference
{
public:
  typedef typename dealii::DoFHandler<dim>::cell_iterator CellIterator;

  template<typename Number, int n_components>
  void
  reinit_vertex_patches(OperatorBase<dim, Number, n_components> const & op)
  {
    dealii::DoFHandler<dim> const & dof_handler = get_dof_handler(op);
    auto const &                    tria        = dof_handler.get_triangulation();

    std::vector<std::vector<std::pair<CellIterator, unsigned int>>> vertex_to_cells(
      tria.n_vertices());
    std::vector<bool> vertex_of_owned_cell(tria.n_vertices(), false);

    for_each_relevant_cell(op, [&](CellIterator const & cell, bool const is_owned) {
      for(unsigned int const v : cell->vertex_indices())
      {
        vertex_to_cells[cell->vertex_index(v)].emplace_back(cell, v);
        if(is_owned)
          vertex_of_owned_cell[cell->vertex_index(v)] = true;
      }
    });

    std::vector<std::vector<std::pair<CellIterator, unsigned int>>> patches;
    for(unsigned int v = 0; v < tria.n_vertices(); ++v)
    {
      if(not vertex_of_owned_cell[v])
        continue;

      auto const & cells = vertex_to_cells[v];
      auto const & first =
        *std::min_element(cells.begin(), cells.end(), [](auto const & a, auto const & b) {
          return a.first->id() < b.first->id();
        });
      if(is_owned(op, first.first))
        patches.push_back(cells);
    }

    reinit(op, patches);
  }

  template<typename Number, int n_components>
  void
  reinit_cell_patches(OperatorBase<dim, Number, n_components> const & op)
  {
    std::vector<std::vector<std::pair<CellIterator, unsigned int>>> patches;
    for_each_relevant_cell(op, [&](CellIterator const & cell, bool const is_owned) {
      if(is_owned)
        patches.push_back({{cell, 0}});
    });

    reinit(op, patches);
  }

  template<typename Number, int n_components>
  void
  reinit_layout_patches(OperatorBase<dim, Number, n_components> const &      op,
                        std::vector<std::vector<Schwarz::PatchCell>> const & patch_cells)
  {
    dealii::DoFHandler<dim> const & dof_handler = get_dof_handler(op);

    std::vector<std::vector<std::pair<CellIterator, unsigned int>>> patches;
    for(auto const & cells : patch_cells)
    {
      patches.emplace_back();
      for(auto const & cell : cells)
        patches.back().emplace_back(CellIterator(&dof_handler.get_triangulation(),
                                                 cell.tria_level,
                                                 cell.tria_index,
                                                 &dof_handler),
                                    cell.copy);
    }

    reinit(op, patches);
  }

  unsigned int
  n_patches() const
  {
    return patch_dofs.size();
  }

  /*
   * Maximum of |(R_P A R_P^T x_P) - y_P| over all patches, relative to the
   * maximum of |R_P A R_P^T x_P|, where x_P and y_P collect the copies of
   * the patch's cells in the block vectors `src` and `dst`.
   */
  template<typename BlockVectorType>
  double
  relative_error(BlockVectorType const & dst, BlockVectorType const & src) const
  {
    typedef typename BlockVectorType::value_type               Number;
    typedef dealii::LinearAlgebra::distributed::Vector<Number> VectorType;

    std::vector<VectorType> src_ext(src.n_blocks()), dst_ext(dst.n_blocks());
    for(unsigned int b = 0; b < src.n_blocks(); ++b)
    {
      src_ext[b].reinit(partitioner);
      src_ext[b].copy_locally_owned_data_from(src.block(b));
      src_ext[b].update_ghost_values();
      dst_ext[b].reinit(partitioner);
      dst_ext[b].copy_locally_owned_data_from(dst.block(b));
      dst_ext[b].update_ghost_values();
    }

    double max_error = 0.0, max_value = 0.0;
    for(unsigned int p = 0; p < patch_dofs.size(); ++p)
    {
      auto const &       dofs   = patch_dofs[p];
      auto const &       copies = patch_copies[p];
      unsigned int const n      = dofs.size();

      dealii::Vector<double> x(n), y(n);
      for(unsigned int i = 0; i < n; ++i)
        x[i] = src_ext[copies[i]](dofs[i]);

      for(unsigned int i = 0; i < n; ++i)
        for(unsigned int j = 0; j < n; ++j)
          y[i] += double(patch_matrices[p](i, j)) * x[j];

      for(unsigned int i = 0; i < n; ++i)
      {
        max_error = std::max(max_error, std::abs(y[i] - double(dst_ext[copies[i]](dofs[i]))));
        max_value = std::max(max_value, std::abs(y[i]));
      }
    }

    MPI_Comm const comm = partitioner->get_mpi_communicator();
    max_error           = dealii::Utilities::MPI::max(max_error, comm);
    max_value           = dealii::Utilities::MPI::max(max_value, comm);
    return max_error / max_value;
  }

private:
  template<typename Number, int n_components>
  static dealii::DoFHandler<dim> const &
  get_dof_handler(OperatorBase<dim, Number, n_components> const & op)
  {
    return op.get_matrix_free().get_dof_handler(op.get_dof_index());
  }

  template<typename Number, int n_components>
  static bool
  is_owned(OperatorBase<dim, Number, n_components> const & op, CellIterator const & cell)
  {
    if(op.get_matrix_free().get_mg_level() != dealii::numbers::invalid_unsigned_int)
      return cell->is_locally_owned_on_level();
    else
      return cell->is_locally_owned();
  }

  /*
   * Calls `function(cell, is_owned)` for the locally owned and ghost cells
   * of the active mesh or the multigrid level of the operator.
   */
  template<typename Number, int n_components, typename Function>
  static void
  for_each_relevant_cell(OperatorBase<dim, Number, n_components> const & op,
                         Function const &                                function)
  {
    dealii::DoFHandler<dim> const & dof_handler = get_dof_handler(op);
    unsigned int const              level       = op.get_matrix_free().get_mg_level();

    if(level != dealii::numbers::invalid_unsigned_int)
    {
      for(auto const & cell : dof_handler.mg_cell_iterators_on_level(level))
        if(cell->is_locally_owned_on_level() or cell->is_ghost_on_level())
          function(cell, cell->is_locally_owned_on_level());
    }
    else
    {
      for(auto const & cell : dof_handler.active_cell_iterators())
        if(cell->is_locally_owned() or cell->is_ghost())
          function(cell, cell->is_locally_owned());
    }
  }

  template<typename Number, int n_components>
  void
  reinit(OperatorBase<dim, Number, n_components> const &                         op,
         std::vector<std::vector<std::pair<CellIterator, unsigned int>>> const & patches)
  {
    dealii::DoFHandler<dim> const & dof_handler = get_dof_handler(op);

    unsigned int const level    = op.get_matrix_free().get_mg_level();
    bool const         on_level = (level != dealii::numbers::invalid_unsigned_int);

    std::vector<dealii::types::global_dof_index> cell_dofs(dof_handler.get_fe().n_dofs_per_cell());

    patch_dofs.clear();
    patch_copies.clear();
    for(auto const & cells : patches)
    {
      std::vector<dealii::types::global_dof_index> dofs;
      std::vector<unsigned int>                    copies;
      for(auto const & [cell, copy] : cells)
      {
        if(on_level)
          cell->get_mg_dof_indices(cell_dofs);
        else
          cell->get_dof_indices(cell_dofs);
        dofs.insert(dofs.end(), cell_dofs.begin(), cell_dofs.end());
        copies.insert(copies.end(), cell_dofs.size(), copy);
      }
      patch_dofs.push_back(dofs);
      patch_copies.push_back(copies);
    }

    std::vector<dealii::FullMatrix<Number>> matrices;
    op.compute_patch_matrices(patch_dofs, matrices);
    patch_matrices.resize(matrices.size());
    for(unsigned int p = 0; p < matrices.size(); ++p)
      patch_matrices[p] = matrices[p];

    // vector layout with all patch degrees of freedom as ghosts
    dealii::IndexSet const & owned =
      on_level ? dof_handler.locally_owned_mg_dofs(level) : dof_handler.locally_owned_dofs();
    dealii::IndexSet ghosts(owned.size());
    for(auto const & dofs : patch_dofs)
    {
      std::vector<dealii::types::global_dof_index> sorted = dofs;
      std::sort(sorted.begin(), sorted.end());
      ghosts.add_indices(sorted.begin(), sorted.end());
    }
    ghosts.subtract_set(owned);
    partitioner =
      std::make_shared<dealii::Utilities::MPI::Partitioner>(owned,
                                                            ghosts,
                                                            dof_handler.get_mpi_communicator());
  }

  std::vector<std::vector<dealii::types::global_dof_index>>  patch_dofs;
  std::vector<std::vector<unsigned int>>                     patch_copies;
  std::vector<dealii::FullMatrix<double>>                    patch_matrices;
  std::shared_ptr<dealii::Utilities::MPI::Partitioner const> partitioner;
};

/*
 * Prints "ok" if `value` is below `tolerance` and the value otherwise, so
 * that the output does not depend on round-off.
 */
inline std::string
check(double const value, double const tolerance)
{
  if(value < tolerance)
    return "ok";
  std::ostringstream str;
  str << std::scientific << std::setprecision(2) << value << " (above " << tolerance << ")";
  return str.str();
}

} // namespace VertexPatchTest
} // namespace ExaDG

#endif /* EXADG_TESTS_VERTEX_PATCH_TEST_UTILITIES_H_ */
