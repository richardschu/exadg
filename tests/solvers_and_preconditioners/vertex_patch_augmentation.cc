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
 * Momentum operator with the exact grad-div augmentation on hypercubes,
 * simplices and mixed meshes with affine and non-affine cells:
 * - the matrix-free operator is equal to the assembled matrix,
 * - VertexPatchSolver::Woodbury with inner iterations is equal to the dense LU
 *   patch solves of the assembled matrix (VertexPatchSolver::Direct),
 * - GMRES with VertexPatchSolver::Woodbury (no inner iterations) gives the
 *   correct solution, and the iterations are robust with respect to the
 *   coefficient of the augmentation,
 * - the operator and the patches are correct after a movement of the mesh, i.e.
 *   equal to the ones that are created for the new position.
 */

// C/C++
#include <iostream>
#include <map>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

// deal.II
#include <deal.II/base/conditional_ostream.h>
#include <deal.II/base/mpi.h>
#include <deal.II/grid/grid_tools.h>
#include <deal.II/lac/la_parallel_vector.h>
#include <deal.II/lac/solver_control.h>
#include <deal.II/lac/solver_gmres.h>
#include <deal.II/lac/trilinos_sparse_matrix.h>

// ExaDG
#include <exadg/grid/grid_utilities.h>
#include <exadg/grid/hyper_rectangle.h>
#include <exadg/incompressible_navier_stokes/spatial_discretization/operators/augmented_momentum_operator.h>
#include <exadg/matrix_free/matrix_free_data.h>
#include <exadg/operators/finite_element.h>
#include <exadg/operators/quadrature.h>
#include <exadg/solvers_and_preconditioners/preconditioners/vertex_patch_preconditioner.h>
#include <exadg/utilities/enum_utilities.h>

using namespace ExaDG;

typedef dealii::LinearAlgebra::distributed::Vector<double> VectorType;

void
fill_random(VectorType & vector)
{
  std::mt19937 generator(dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) + 1);
  std::uniform_real_distribution<double> distribution(-1.0, 1.0);
  for(unsigned int i = 0; i < vector.locally_owned_size(); ++i)
    vector.local_element(i) = distribution(generator);
}

double
relative_difference(VectorType const & a, VectorType const & b)
{
  VectorType difference(a);
  difference -= b;
  return difference.l2_norm() / b.l2_norm();
}

template<int dim>
void
deform(dealii::Triangulation<dim> & tria)
{
  dealii::GridTools::transform(
    [](dealii::Point<dim> const & p) {
      dealii::Point<dim> q = p;
      q[0] *= 1.0 + 0.3 * p[1];
      return q;
    },
    tria);
}

template<int dim>
void
create_grid(Grid<dim> & grid, ElementType const element_type, bool const deformed)
{
  GridData grid_data;
  grid_data.element_type                 = element_type;
  grid_data.triangulation_type           = TriangulationType::FullyDistributed;
  grid_data.create_coarse_triangulations = false;

  GridUtilities::create_triangulation<dim>(
    grid,
    MPI_COMM_WORLD,
    grid_data,
    [&](dealii::Triangulation<dim> & tria,
        GridUtilities::PeriodicFacePairs<dim> &,
        unsigned int const,
        std::vector<unsigned int> const &) {
      dealii::Point<dim> p1, p2;
      for(unsigned int d = 0; d < dim; ++d)
        p2[d] = 1.0;

      // four layers contain all types of cells in 3d
      std::vector<unsigned int> repetitions(dim, dim == 2 ? 4 : 2);
      repetitions[dim - 1] = 4;
      create_subdivided_hyper_rectangle(
        tria, repetitions, p1, p2, element_type, true /* colorize */);

      if(deformed)
        deform(tria);
    },
    {});
}

template<int dim>
class Problem
{
public:
  typedef IncNS::AugmentedMomentumOperator<dim, double> Operator;

  static unsigned int const degree = 2;

  Problem(ElementType const element_type, bool const deformed) : element_type(element_type)
  {
    create_grid(grid, element_type, deformed);

    GridUtilities::create_mapping(mapping, element_type, 1 /* mapping_degree */);

    dof_handler_u.reinit(*grid.triangulation);
    dof_handler_p.reinit(*grid.triangulation);
    distribute_dofs(dof_handler_u,
                    *create_finite_element<dim>(element_type, true /* is_dg */, dim, degree));
    distribute_dofs(dof_handler_p,
                    *create_finite_element<dim>(element_type, true /* is_dg */, 1, degree - 1));

    constraints.close();

    matrix_free_data.append_mapping_flags(
      IncNS::Operators::ViscousKernel<dim, double>::get_mapping_flags(true, true));
    matrix_free_data.append_mapping_flags(
      IncNS::Operators::DivergenceKernel<dim, double>::get_mapping_flags());
    matrix_free_data.append_mapping_flags(
      IncNS::Operators::GradientKernel<dim, double>::get_mapping_flags());
    matrix_free_data.append_mapping_flags(MassKernel<dim, double>::get_mapping_flags());
    // the blocks of the augmentation need the faces of all neighbors
    matrix_free_data.data.hold_all_faces_to_owned_cells = true;

    matrix_free_data.insert_dof_handler(&dof_handler_u, "velocity");
    matrix_free_data.insert_constraint(&constraints, "velocity");
    matrix_free_data.insert_dof_handler(&dof_handler_p, "pressure");
    matrix_free_data.insert_constraint(&constraints, "pressure");
    matrix_free_data.insert_quadrature(*create_quadrature<dim>(element_type, degree + 1),
                                       "velocity");
    matrix_free_data.insert_quadrature(*create_quadrature<dim>(element_type, degree), "pressure");

    matrix_free.reinit(*mapping,
                       matrix_free_data.get_dof_handler_vector(),
                       matrix_free_data.get_constraint_vector(),
                       matrix_free_data.get_quadrature_vector(),
                       matrix_free_data.data);

    // Neumann boundary at the upper end of the last direction
    auto const zero = std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim);
    for(dealii::types::boundary_id id = 0; id < 2 * dim - 1; ++id)
    {
      bc_u->dirichlet_bc[id] = zero;
      bc_p->neumann_bc.insert(id);
    }
    bc_u->neumann_bc[2 * dim - 1]   = zero;
    bc_p->dirichlet_bc[2 * dim - 1] = std::make_shared<dealii::Functions::ZeroFunction<dim>>(1);
  }

  void
  initialize_operator(Operator & op, double const gamma, bool const viscosity_weighting) const
  {
    IncNS::MomentumOperatorData<dim> data;
    data.bc                                        = bc_u;
    data.viscous_problem                           = true;
    data.viscous_kernel_data.IP_factor             = 1.0;
    data.viscous_kernel_data.viscosity             = 1.0;
    data.viscous_kernel_data.viscosity_is_variable = viscosity_weighting;
    data.viscous_kernel_data.formulation_viscous_term =
      IncNS::FormulationViscousTerm::DivergenceFormulation;
    data.viscous_kernel_data.IP_formulation = IncNS::InteriorPenaltyFormulation::SIPG;

    IncNS::AugmentedMomentumOperatorData<dim> augmentation_data;
    augmentation_data.gamma                            = gamma;
    augmentation_data.use_variable_viscosity_weighting = viscosity_weighting;
    augmentation_data.quad_index_pressure = matrix_free_data.get_quad_index("pressure");
    // the matrix-free implementation needs affine cells
    if(element_type != ElementType::Hypercube)
      augmentation_data.inverse_mass_parameters.implementation_type =
        InverseMassType::BlockMatrices;
    augmentation_data.divergence_data.bc = bc_u;
    augmentation_data.gradient_data.bc   = bc_p;

    op.initialize(matrix_free, constraints, data, augmentation_data, *mapping);
  }

  void
  move_mesh()
  {
    deform(*grid.triangulation);
    matrix_free.update_mapping(*mapping);
  }

  ElementType const element_type;

  Grid<dim>                             grid;
  std::shared_ptr<dealii::Mapping<dim>> mapping;

  dealii::DoFHandler<dim>           dof_handler_u, dof_handler_p;
  dealii::AffineConstraints<double> constraints;

  MatrixFreeData<dim, double>     matrix_free_data;
  dealii::MatrixFree<dim, double> matrix_free;

  std::shared_ptr<IncNS::BoundaryDescriptorU<dim>> bc_u =
    std::make_shared<IncNS::BoundaryDescriptorU<dim>>();
  std::shared_ptr<IncNS::BoundaryDescriptorP<dim>> bc_p =
    std::make_shared<IncNS::BoundaryDescriptorP<dim>>();
};

void
check(std::string const &                name,
      double const                       error,
      double const                       tolerance,
      dealii::ConditionalOStream const & pcout)
{
  pcout << "  " << name << ": ";
  if(error < tolerance)
    pcout << "OK" << std::endl;
  else
    pcout << "FAIL, error = " << error << std::endl;
}

template<int dim>
void
test(ElementType const element_type, bool const deformed, dealii::ConditionalOStream const & pcout)
{
  typedef typename Problem<dim>::Operator Operator;

  Problem<dim> const problem(element_type, deformed);

  pcout << "dim = " << dim << ", " << Utilities::enum_to_string(element_type)
        << (deformed ? ", deformed: " : ", Cartesian: ")
        << problem.grid.triangulation->n_global_active_cells() << " cells, "
        << problem.dof_handler_u.n_dofs() << " DoFs" << std::endl;

  std::map<VertexPatchCombination, unsigned int> n_iterations_reference;

  for(double const gamma : {1.0, 1.0e3})
  {
    Operator op;
    problem.initialize_operator(op, gamma, false /* viscosity_weighting */);

    VectorType src, dst, reference;
    op.initialize_dof_vector(src);
    op.initialize_dof_vector(dst);
    op.initialize_dof_vector(reference);
    fill_random(src);

    std::stringstream gamma_string;
    gamma_string << "gamma = " << gamma << ", ";

    auto const check = [&](std::string const & name, double const error, double const tolerance) {
      ::check(gamma_string.str() + name, error, tolerance, pcout);
    };

    dealii::TrilinosWrappers::SparseMatrix matrix;
    op.init_system_matrix(matrix, MPI_COMM_WORLD);
    op.calculate_system_matrix(matrix);
    op.vmult(dst, src);
    matrix.vmult(reference, src);
    check("operator equal to matrix", relative_difference(dst, reference), 1.0e-11);

    // iterations of GMRES for the solution src
    auto const solve = [&](VertexPatchData const & patch_data) {
      VertexPatchPreconditioner<Operator> preconditioner(op, true, patch_data);

      op.vmult(reference, src);
      dst = 0.0;
      dealii::ReductionControl                        control(1000, 1.0e-30, 1.0e-10, false, false);
      dealii::SolverGMRES<VectorType>::AdditionalData gmres_data;
      gmres_data.max_basis_size        = 1000;
      gmres_data.right_preconditioning = true;
      dealii::SolverGMRES<VectorType> solver(control, gmres_data);
      solver.solve(op, dst, reference, preconditioner);

      return control.last_step();
    };

    for(auto const combination :
        {VertexPatchCombination::Additive, VertexPatchCombination::Multiplicative})
    {
      std::string const name = Utilities::enum_to_string(combination);

      VertexPatchData lu, woodbury_iterative, woodbury;
      lu.combination  = combination;
      lu.solver       = VertexPatchSolver::Direct;
      lu.lu_precision = VertexPatchLUPrecision::Double;

      woodbury.combination = combination;
      woodbury.solver      = VertexPatchSolver::Woodbury;

      woodbury_iterative                           = woodbury;
      woodbury_iterative.woodbury_inner_iterations = 500;
      woodbury_iterative.solver_data.rel_tol       = 1.0e-12;

      VertexPatchPreconditioner<Operator>(op, true, lu).vmult(reference, src);
      VertexPatchPreconditioner<Operator>(op, true, woodbury_iterative).vmult(dst, src);
      check(name + " Woodbury patches equal to LU", relative_difference(dst, reference), 1.0e-6);

      unsigned int const n_iterations = solve(woodbury);
      check(name + " Woodbury patches, solution", relative_difference(dst, src), 1.0e-6);

      // robustness with respect to gamma
      if(gamma == 1.0)
        n_iterations_reference[combination] = n_iterations;
      else
        check(name + " Woodbury patches, increase of iterations",
              double(n_iterations) / n_iterations_reference.at(combination),
              2.0);
    }
  }
}

template<int dim>
void
test_moving_mesh(ElementType const element_type, dealii::ConditionalOStream const & pcout)
{
  typedef typename Problem<dim>::Operator Operator;

  pcout << "dim = " << dim << ", " << Utilities::enum_to_string(element_type)
        << ", moved mesh:" << std::endl;

  for(bool const viscosity_weighting : {false, true})
  {
    Problem<dim>       problem(element_type, false /* deformed */);
    Problem<dim> const problem_reference(element_type, true /* deformed */);

    Operator op, op_reference;
    problem.initialize_operator(op, 10.0, viscosity_weighting);
    problem_reference.initialize_operator(op_reference, 10.0, viscosity_weighting);

    VectorType src, dst, reference;
    op.initialize_dof_vector(src);
    op.initialize_dof_vector(dst);
    op.initialize_dof_vector(reference);
    fill_random(src);

    std::string const prefix = viscosity_weighting ? "viscosity weighting, " : "";

    // different versions of the patches
    std::vector<std::pair<std::string, VertexPatchData>> patches;
    for(auto const solver : {VertexPatchSolver::Direct, VertexPatchSolver::Woodbury})
    {
      VertexPatchData data;
      data.solver       = solver;
      data.lu_precision = VertexPatchLUPrecision::Double;
      patches.emplace_back(Utilities::enum_to_string(solver), data);
    }
    {
      VertexPatchData data = patches.back().second;
      data.combination     = VertexPatchCombination::Multiplicative;
      patches.emplace_back("Woodbury, multiplicative", data);

      data                           = patches[1].second;
      data.woodbury_inner_iterations = 500;
      data.solver_data.rel_tol       = 1.0e-12;
      patches.emplace_back("Woodbury, inner iterations", data);

      data                                  = patches[1].second;
      data.woodbury_cache_unweighted_traces = false;
      patches.emplace_back("Woodbury, no cache", data);
    }

    std::vector<std::shared_ptr<VertexPatchPreconditioner<Operator>>> preconditioners;
    for(auto const & [name, data] : patches)
    {
      preconditioners.push_back(
        std::make_shared<VertexPatchPreconditioner<Operator>>(op, true, data));
      preconditioners.back()->vmult(dst, src);
    }

    problem.move_mesh();
    op.update_after_grid_motion();

    op.vmult(dst, src);
    op_reference.vmult(reference, src);
    check(prefix + "operator", relative_difference(dst, reference), 1.0e-11, pcout);

    for(unsigned int i = 0; i < patches.size(); ++i)
    {
      VertexPatchPreconditioner<Operator>(op_reference, true, patches[i].second)
        .vmult(reference, src);
      preconditioners[i]->vmult(dst, src);
      double const difference_without_update = relative_difference(dst, reference);

      preconditioners[i]->update();
      preconditioners[i]->vmult(dst, src);
      check(prefix + patches[i].first,
            difference_without_update < 1.0e-3 ? 1.0 : relative_difference(dst, reference),
            1.0e-9,
            pcout);
    }
  }
}

int
main(int argc, char ** argv)
{
  try
  {
    dealii::Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);

    dealii::ConditionalOStream pcout(std::cout,
                                     dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0);

    for(ElementType const element_type :
        {ElementType::Hypercube, ElementType::Simplex, ElementType::Mixed})
    {
      for(bool const deformed : {false, true})
      {
        test<2>(element_type, deformed, pcout);
        test<3>(element_type, deformed, pcout);
      }
      test_moving_mesh<2>(element_type, pcout);
      test_moving_mesh<3>(element_type, pcout);
    }
  }
  catch(std::exception & exc)
  {
    std::cerr << "Exception on processing: " << std::endl << exc.what() << std::endl;
    return 1;
  }
  return 0;
}
