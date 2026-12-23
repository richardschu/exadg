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
 * Short test of h-adaptivity on 3D simplices with a FullyDistributed
 * triangulation and more than two processes: unsteady convection-diffusion
 * with BDF2, an explicit convective term and h-multigrid, refining and
 * coarsening in every time step. The solution u = (1 + t^2) q(x) with a
 * harmonic quadratic q is represented exactly by every mesh, such that the
 * error is due to the time discretization only, and refining and coarsening
 * must give the same error as no adaptivity. Errors in the parallel mesh
 * adaptation, the transfer of the solution vectors, the recomputation of the
 * convective terms of former time steps or the multigrid levels show up as
 * a much larger error.
 */

// C/C++
#include <cmath>
#include <iostream>
#include <sstream>
#include <utility>

// deal.II
#include <deal.II/base/function.h>
#include <deal.II/base/mpi.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/numerics/vector_tools.h>

// ExaDG
#include <exadg/convection_diffusion/driver.h>
#include <exadg/convection_diffusion/postprocessor/postprocessor_base.h>
#include <exadg/convection_diffusion/user_interface/application_base.h>
#include <exadg/operators/quadrature.h>

using namespace ExaDG;

namespace
{
unsigned int constexpr dim = 3;

struct ScopedSilenceCout
{
  std::streambuf *   old_buf;
  std::ostringstream sink;

  ScopedSilenceCout() : old_buf(std::cout.rdbuf(sink.rdbuf()))
  {
  }

  ~ScopedSilenceCout()
  {
    std::cout.rdbuf(old_buf);
  }
};

dealii::Tensor<1, dim>
advection_velocity()
{
  dealii::Tensor<1, dim> v;
  v[0] = 0.5;
  v[1] = 0.3;
  v[2] = -0.2;
  return v;
}

// u = (1 + t^2) q(x) with q = x^2 + x y - y^2 + x z and laplace(q) = 0
class Solution : public dealii::Function<dim>
{
public:
  Solution() : dealii::Function<dim>(1, 0.0)
  {
  }

  double
  value(dealii::Point<dim> const & p, unsigned int const /*component*/ = 0) const override
  {
    double const t = this->get_time();
    return (1.0 + t * t) * (p[0] * p[0] + p[0] * p[1] - p[1] * p[1] + p[0] * p[2]);
  }
};

// u_t + v . grad(u) - kappa laplace(u)
class RightHandSide : public dealii::Function<dim>
{
public:
  RightHandSide() : dealii::Function<dim>(1, 0.0)
  {
  }

  double
  value(dealii::Point<dim> const & p, unsigned int const /*component*/ = 0) const override
  {
    double const t = this->get_time(), x = p[0], y = p[1], z = p[2];
    double const q = x * x + x * y - y * y + x * z;
    auto const   v = advection_velocity();
    return 2.0 * t * q +
           (1.0 + t * t) * (v[0] * (2.0 * x + y + z) + v[1] * (x - 2.0 * y) + v[2] * x);
  }
};

class ConstantVelocity : public dealii::Function<dim>
{
public:
  ConstantVelocity() : dealii::Function<dim>(dim, 0.0)
  {
  }

  double
  value(dealii::Point<dim> const &, unsigned int const component = 0) const override
  {
    return advection_velocity()[component];
  }
};

// the number of cells per level and the error after each time step
struct Record
{
  std::vector<std::vector<unsigned int>> n_cells_per_level;
  std::vector<double>                    l2_errors;
};

class ErrorPostProcessor : public ConvDiff::PostProcessorBase<dim, double>
{
public:
  using VectorType = typename ConvDiff::PostProcessorBase<dim, double>::VectorType;

  ErrorPostProcessor(std::shared_ptr<Record> const & record_in, MPI_Comm const & mpi_comm_in)
    : record(record_in), mpi_comm(mpi_comm_in)
  {
  }

  void
  setup(ConvDiff::Operator<dim, double> const & pde_operator_in,
        bool const /*restarted_simulation*/) override
  {
    pde_operator = &pde_operator_in;
  }

  void
  setup_after_coarsening_and_refinement() override
  {
  }

  void
  do_postprocessing(VectorType const & solution,
                    double const       time                     = 0.0,
                    types::time_step const /*time_step_number*/ = numbers::steady_timestep) override
  {
    auto const & dof_handler = pde_operator->get_dof_handler();
    auto const & tria        = dof_handler.get_triangulation();

    VectorType ghosted;
    ghosted.reinit(dof_handler.locally_owned_dofs(),
                   dealii::DoFTools::extract_locally_relevant_dofs(dof_handler),
                   mpi_comm);
    ghosted.copy_locally_owned_data_from(solution);
    ghosted.update_ghost_values();

    Solution exact;
    exact.set_time(time);
    auto const quad =
      create_quadrature<dim>(get_element_type(tria), dof_handler.get_fe().degree + 2);
    dealii::Vector<double> diff_per_cell(tria.n_active_cells());
    dealii::VectorTools::integrate_difference(*pde_operator->get_mapping(),
                                              dof_handler,
                                              ghosted,
                                              exact,
                                              diff_per_cell,
                                              (*quad)[0],
                                              dealii::VectorTools::L2_norm);

    std::vector<unsigned int> n_cells_per_level(tria.n_global_levels());
    for(auto const & cell : tria.active_cell_iterators())
      if(cell->is_locally_owned())
        ++n_cells_per_level[cell->level()];
    dealii::Utilities::MPI::sum(dealii::make_array_view(std::as_const(n_cells_per_level)),
                                mpi_comm,
                                dealii::make_array_view(n_cells_per_level));
    record->n_cells_per_level.push_back(n_cells_per_level);
    record->l2_errors.push_back(
      dealii::VectorTools::compute_global_error(tria, diff_per_cell, dealii::VectorTools::L2_norm));
  }

private:
  ConvDiff::Operator<dim, double> const * pde_operator = nullptr;
  std::shared_ptr<Record>                 record;
  MPI_Comm                                mpi_comm;
};

class Application : public ConvDiff::ApplicationBase<dim, double>
{
public:
  Application(bool const                      adaptive_in,
              std::shared_ptr<Record> const & record_in,
              MPI_Comm const &                comm)
    : ConvDiff::ApplicationBase<dim, double>("", comm), adaptive(adaptive_in), record(record_in)
  {
  }

protected:
  void
  parse_parameters() override
  {
  }

private:
  void
  set_parameters() override
  {
    auto & p = this->param;

    p.problem_type                  = ConvDiff::ProblemType::Unsteady;
    p.equation_type                 = ConvDiff::EquationType::ConvectionDiffusion;
    p.analytical_velocity_field     = true;
    p.right_hand_side               = true;
    p.formulation_convective_term   = ConvDiff::FormulationConvectiveTerm::DivergenceFormulation;
    p.start_time                    = 0.0;
    p.end_time                      = 0.05;
    p.diffusivity                   = 0.03;
    p.temporal_discretization       = ConvDiff::TemporalDiscretization::BDF;
    p.order_time_integrator         = 2;
    p.start_with_low_order          = false;
    p.treatment_of_convective_term  = ConvDiff::TreatmentOfConvectiveTerm::Explicit;
    p.calculation_of_time_step_size = ConvDiff::TimeStepCalculation::UserSpecified;
    p.time_step_size                = 0.01;

    p.grid.element_type                 = ElementType::Simplex;
    p.grid.triangulation_type           = TriangulationType::FullyDistributed;
    p.grid.n_refine_global              = 2;
    p.grid.create_coarse_triangulations = true;
    p.degree                            = 2;
    p.mapping_degree                    = 1;
    p.mapping_degree_coarse_grids       = 1;

    p.numerical_flux_convective_operator =
      ConvDiff::NumericalFluxConvectiveOperator::LaxFriedrichsFlux;
    p.IP_factor = 1.0;

    // fractions of zero keep the mesh of the run without adaptivity
    p.enable_adaptivity                          = true;
    p.amr_data.trigger_every_n_time_steps        = 1;
    p.amr_data.minimum_refinement_level          = 1;
    p.amr_data.maximum_refinement_level          = 3;
    p.amr_data.fraction_of_cells_to_be_refined   = adaptive ? 0.15 : 0.0;
    p.amr_data.fraction_of_cells_to_be_coarsened = adaptive ? 0.6 : 0.0;

    p.solver_data           = SolverData(500, 1.e-14, 1.e-12, LinearSolver::GMRES, 100);
    p.preconditioner        = ConvDiff::Preconditioner::Multigrid;
    p.update_preconditioner = true;
    p.mg_operator_type      = ConvDiff::MultigridOperatorType::ReactionDiffusion;
    p.multigrid_data.type   = MultigridType::hMG;
    p.multigrid_data.smoother_data.smoother          = MultigridSmoother::Jacobi;
    p.multigrid_data.smoother_data.preconditioner    = PreconditionerSmoother::BlockJacobi;
    p.multigrid_data.smoother_data.iterations        = 4;
    p.multigrid_data.smoother_data.relaxation_factor = 0.8;
    p.multigrid_data.coarse_problem.solver           = MultigridCoarseGridSolver::GMRES;
    p.multigrid_data.coarse_problem.preconditioner = MultigridCoarseGridPreconditioner::BlockJacobi;
  }

  void
  create_grid(Grid<dim> &                                       grid,
              std::shared_ptr<dealii::Mapping<dim>> &           mapping,
              std::shared_ptr<MultigridMappings<dim, double>> & multigrid_mappings) override
  {
    auto const lambda_create_triangulation =
      [&](dealii::Triangulation<dim, dim> & tria,
          std::vector<dealii::GridTools::PeriodicFacePair<
            typename dealii::Triangulation<dim>::cell_iterator>> &,
          unsigned int const global_refinements,
          std::vector<unsigned int> const & /*vector_local_refinements*/) {
        dealii::GridGenerator::subdivided_hyper_cube_with_simplices(tria, 2, -1.0, 1.0);
        tria.refine_global(global_refinements);
      };

    GridUtilities::create_triangulation_with_multigrid<dim>(grid,
                                                            this->mpi_comm,
                                                            this->param.grid,
                                                            this->param.involves_h_multigrid(),
                                                            lambda_create_triangulation,
                                                            {});

    GridUtilities::create_mapping_with_multigrid(mapping,
                                                 multigrid_mappings,
                                                 this->param.grid.element_type,
                                                 this->param.mapping_degree,
                                                 this->param.mapping_degree_coarse_grids,
                                                 this->param.involves_h_multigrid());
  }

  void
  set_boundary_descriptor() override
  {
    this->boundary_descriptor->dirichlet_bc.insert({0, std::make_shared<Solution>()});
  }

  void
  set_field_functions() override
  {
    this->field_functions->initial_solution = std::make_shared<Solution>();
    this->field_functions->right_hand_side  = std::make_shared<RightHandSide>();
    this->field_functions->velocity         = std::make_shared<ConstantVelocity>();
  }

  std::shared_ptr<ConvDiff::PostProcessorBase<dim, double>>
  create_postprocessor() override
  {
    return std::make_shared<ErrorPostProcessor>(record, this->mpi_comm);
  }

  bool                    adaptive;
  std::shared_ptr<Record> record;
};

Record
run(bool const adaptive, MPI_Comm const & mpi_comm)
{
  auto record = std::make_shared<Record>();
  {
    ScopedSilenceCout silence;
    auto              app = std::make_shared<Application>(adaptive, record, mpi_comm);
    auto driver = std::make_shared<ConvDiff::Driver<dim, double>>(mpi_comm, app, true, false);
    driver->setup();
    driver->solve();
  }
  return *record;
}
} // namespace

int
main(int argc, char ** argv)
{
  dealii::Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);
  MPI_Comm const                           mpi_comm = MPI_COMM_WORLD;
  dealii::ConditionalOStream               pcout(std::cout,
                                   dealii::Utilities::MPI::this_mpi_process(mpi_comm) == 0);

  Record const with_amr = run(true, mpi_comm);
  Record const no_amr   = run(false, mpi_comm);

  // all cells start on level 2
  std::string history;
  bool        refined = false, coarsened = false;
  for(auto const & levels : with_amr.n_cells_per_level)
  {
    for(unsigned int l = 0; l < levels.size(); ++l)
    {
      refined   = refined or (l > 2 and levels[l] > 0);
      coarsened = coarsened or (l < 2 and levels[l] > 0);
      history += std::to_string(levels[l]) + " ";
    }
    history += "| ";
  }
  AssertThrow(refined and coarsened,
              dealii::ExcMessage("The mesh has to be refined and coarsened, cells per level: " +
                                 history));
  AssertThrow(no_amr.n_cells_per_level.back() == no_amr.n_cells_per_level.front(),
              dealii::ExcMessage("The mesh without adaptivity changed."));
  AssertThrow(with_amr.l2_errors.back() < 1.5 * no_amr.l2_errors.back(),
              dealii::ExcMessage(
                "Error with AMR " + dealii::Utilities::to_string(with_amr.l2_errors.back()) +
                ", without " + dealii::Utilities::to_string(no_amr.l2_errors.back())));

  pcout << "3D FullyDistributed simplex AMR with h-multigrid: ok" << std::endl;

  return 0;
}
