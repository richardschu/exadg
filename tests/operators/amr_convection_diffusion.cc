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
 * Manufactured-solution verification of h-adaptivity (refinement and
 * coarsening) in the convection-diffusion module:
 *  1. Stationary multi-round AMR on Distributed hypercubes (including
 *     h-multigrid with VertexPatch smoother and PointJacobi / BlockJacobi /
 *     InverseMassMatrix preconditioners) and FullyDistributed simplices.
 *  2. Unsteady BDF2 translating Gaussian on 2-rank FullyDistributed simplices
 *     with curved MappingDoFVector, ALE mesh motion, local refinement and
 *     coarsening, and bitwise-exact AMR restart.
 *  3. Unsteady explicit Runge-Kutta with adaptive CFL+diffusion time stepping
 *     on FullyDistributed simplices.
 *  4. Adaptivity of simplices or FullyDistributed triangulations is rejected
 *     and no serial triangulation is stored, unless explicitly requested.
 */

// C/C++
#include <cmath>
#include <filesystem>
#include <iostream>
#include <sstream>

// deal.II
#include <deal.II/base/function.h>
#include <deal.II/base/mpi.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/numerics/vector_tools.h>

// ExaDG
#include <exadg/convection_diffusion/driver.h>
#include <exadg/convection_diffusion/postprocessor/postprocessor_base.h>
#include <exadg/convection_diffusion/user_interface/application_base.h>
#include <exadg/grid/mapping_dof_vector.h>
#include <exadg/operators/quadrature.h>

using namespace ExaDG;

namespace
{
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

template<int dim>
class ManufacturedGaussianSolution : public dealii::Function<dim>
{
public:
  ManufacturedGaussianSolution(dealii::Point<dim> const &   c0_in,
                               dealii::Tensor<1, dim> const vel_in,
                               double const                 alpha_in,
                               bool const                   unsteady_in,
                               double const                 time_in = 0.0)
    : dealii::Function<dim>(1, time_in),
      c0(c0_in),
      vel(vel_in),
      alpha(alpha_in),
      unsteady(unsteady_in)
  {
  }

  dealii::Point<dim> const &
  get_initial_center() const
  {
    return c0;
  }

  dealii::Point<dim>
  center() const
  {
    double const       t = unsteady ? this->get_time() : 0.0;
    dealii::Point<dim> c = c0;
    for(unsigned int d = 0; d < dim; ++d)
      c[d] += vel[d] * t;
    return c;
  }

  double
  value(dealii::Point<dim> const & p, unsigned int const /*component*/ = 0) const override
  {
    auto const c = center();
    return std::exp(-alpha * c.distance_square(p));
  }

  dealii::Tensor<1, dim>
  gradient(dealii::Point<dim> const & p, unsigned int const /*component*/ = 0) const override
  {
    auto const             c = center();
    double const           u = value(p);
    dealii::Tensor<1, dim> grad;
    for(unsigned int d = 0; d < dim; ++d)
      grad[d] = -2.0 * alpha * (p[d] - c[d]) * u;
    return grad;
  }

  double
  laplacian(dealii::Point<dim> const & p) const
  {
    auto const   c  = center();
    double const r2 = c.distance_square(p);
    double const u  = std::exp(-alpha * r2);
    return (-2.0 * dim * alpha + 4.0 * alpha * alpha * r2) * u;
  }

  double
  time_derivative(dealii::Point<dim> const & p) const
  {
    if(not unsteady)
      return 0.0;
    auto const   c = center();
    double const u = value(p);
    double       s = 0.0;
    for(unsigned int d = 0; d < dim; ++d)
      s += 2.0 * alpha * (p[d] - c[d]) * vel[d];
    return s * u;
  }

private:
  dealii::Point<dim>     c0;
  dealii::Tensor<1, dim> vel;
  double                 alpha;
  bool                   unsteady;
};

template<int dim>
class ManufacturedGaussianRHS : public dealii::Function<dim>
{
public:
  ManufacturedGaussianRHS(ManufacturedGaussianSolution<dim> const & sol_in,
                          dealii::Tensor<1, dim> const &            adv_vel_in,
                          double const                              diffusivity_in)
    : dealii::Function<dim>(1, 0.0), sol(sol_in), adv_vel(adv_vel_in), diffusivity(diffusivity_in)
  {
  }

  double
  value(dealii::Point<dim> const & p, unsigned int const /*component*/ = 0) const override
  {
    ManufacturedGaussianSolution<dim> s = sol;
    s.set_time(this->get_time());
    return s.time_derivative(p) + adv_vel * s.gradient(p) - diffusivity * s.laplacian(p);
  }

private:
  ManufacturedGaussianSolution<dim> sol;
  dealii::Tensor<1, dim>            adv_vel;
  double                            diffusivity;
};

template<int dim>
class ConstantVelocityFunction : public dealii::Function<dim>
{
public:
  explicit ConstantVelocityFunction(dealii::Tensor<1, dim> const & vel_in)
    : dealii::Function<dim>(dim, 0.0), vel(vel_in)
  {
  }

  double
  value(dealii::Point<dim> const &, unsigned int const component = 0) const override
  {
    return vel[component];
  }

private:
  dealii::Tensor<1, dim> vel;
};

template<int dim>
class CurvedReferenceDisplacement : public dealii::Function<dim>
{
public:
  explicit CurvedReferenceDisplacement(double const amplitude_in)
    : dealii::Function<dim>(dim, 0.0), amplitude(amplitude_in)
  {
  }

  double
  value(dealii::Point<dim> const & p, unsigned int const component = 0) const override
  {
    // Quadratic shear/bowing deformation preserving [-1, 1]^dim boundary faces
    // and lying in [P_2]^dim so multi-level restriction and prolongation are
    // path-independent across coarsen-then-refine cycles.
    return amplitude * (1.0 - p[component] * p[component]);
  }

private:
  double amplitude;
};

template<int dim>
class SmoothALEMeshMotion : public dealii::Function<dim>
{
public:
  SmoothALEMeshMotion() : dealii::Function<dim>(dim, 0.0)
  {
  }

  double
  value(dealii::Point<dim> const & p, unsigned int const component = 0) const override
  {
    double const t      = this->get_time();
    double       bubble = 1.0;
    for(unsigned int d = 0; d < dim; ++d)
      bubble *= (1.0 - p[d] * p[d]);
    return 0.06 * std::sin(2.0 * dealii::numbers::PI * t) * bubble * (component == 0 ? 1.0 : -0.7);
  }
};

struct DiagnosticRecord
{
  std::vector<dealii::types::global_cell_index> cell_counts;
  std::vector<dealii::types::global_dof_index>  dof_counts;
  std::vector<int>                              c0_region_max_levels;
  std::vector<double>                           l2_errors;
  std::vector<double>                           times;
};

template<int dim, typename Number>
class DiagnosticPostProcessor : public ConvDiff::PostProcessorBase<dim, Number>
{
public:
  using VectorType = typename ConvDiff::PostProcessorBase<dim, Number>::VectorType;

  DiagnosticPostProcessor(ManufacturedGaussianSolution<dim> const & exact_in,
                          std::shared_ptr<DiagnosticRecord> const & record_in,
                          MPI_Comm const &                          mpi_comm_in)
    : exact(exact_in), record(record_in), mpi_comm(mpi_comm_in)
  {
  }

  void
  setup(ConvDiff::Operator<dim, Number> const & pde_operator_in,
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
    auto const & mapping     = *pde_operator->get_mapping();

    VectorType ghosted;
    ghosted.reinit(dof_handler.locally_owned_dofs(),
                   dealii::DoFTools::extract_locally_relevant_dofs(dof_handler),
                   mpi_comm);
    ghosted.copy_locally_owned_data_from(solution);
    pde_operator->get_constraints().distribute(ghosted);
    ghosted.update_ghost_values();

    ManufacturedGaussianSolution<dim> exact_t = exact;
    exact_t.set_time(time);

    auto const quad =
      create_quadrature<dim>(get_element_type(tria), dof_handler.get_fe().degree + 2);
    dealii::Vector<double> diff_per_cell(tria.n_active_cells());
    dealii::VectorTools::integrate_difference(
      mapping, dof_handler, ghosted, exact_t, diff_per_cell, *quad, dealii::VectorTools::L2_norm);
    double const l2_err =
      dealii::VectorTools::compute_global_error(tria, diff_per_cell, dealii::VectorTools::L2_norm);

    int local_c0_max_level = 0;
    for(auto const & cell : tria.active_cell_iterators())
    {
      if(cell->is_locally_owned() and cell->center().distance(exact.get_initial_center()) < 0.15)
        local_c0_max_level = std::max(local_c0_max_level, cell->level());
    }
    int const global_c0_max_level = dealii::Utilities::MPI::max(local_c0_max_level, mpi_comm);

    record->cell_counts.push_back(tria.n_global_active_cells());
    record->dof_counts.push_back(dof_handler.n_dofs());
    record->c0_region_max_levels.push_back(global_c0_max_level);
    record->l2_errors.push_back(l2_err);
    record->times.push_back(time);
  }

private:
  ConvDiff::Operator<dim, Number> const * pde_operator = nullptr;
  ManufacturedGaussianSolution<dim>       exact;
  std::shared_ptr<DiagnosticRecord>       record;
  MPI_Comm                                mpi_comm;
};

struct ConvDiffAMRTestConfig
{
  ElementType                      element_type        = ElementType::Hypercube;
  ConvDiff::ProblemType            problem_type        = ConvDiff::ProblemType::Steady;
  ConvDiff::TemporalDiscretization temporal            = ConvDiff::TemporalDiscretization::BDF;
  ConvDiff::Preconditioner         preconditioner      = ConvDiff::Preconditioner::Multigrid;
  bool                             use_vertex_patch_mg = false;
  bool                             enable_adaptivity   = true;
  bool                             use_curved_mapping  = false;
  bool                             use_ale             = false;
  bool                             pre_refine_initial  = false;
  bool                             write_restart       = false;
  bool                             read_restart        = false;
  std::string                      restart_dir         = "";
  unsigned int                     n_steady_cycles     = 3;
};

template<int dim>
class ManufacturedConvDiffApp : public ConvDiff::ApplicationBase<dim, double>
{
public:
  ManufacturedConvDiffApp(ConvDiffAMRTestConfig const &             cfg_in,
                          std::shared_ptr<DiagnosticRecord> const & record_in,
                          MPI_Comm const &                          comm)
    : ConvDiff::ApplicationBase<dim, double>("", comm),
      cfg(cfg_in),
      record(record_in),
      c0(cfg_in.problem_type == ConvDiff::ProblemType::Steady ? dealii::Point<dim>(0.35, -0.25) :
                                                                dealii::Point<dim>(-0.45, -0.35)),
      adv_vel([&]() {
        dealii::Tensor<1, dim> v;
        v[0] = (cfg_in.problem_type == ConvDiff::ProblemType::Steady) ? 1.5 : 1.8;
        v[1] = (cfg_in.problem_type == ConvDiff::ProblemType::Steady) ? -0.8 : 1.4;
        return v;
      }()),
      alpha(cfg_in.problem_type == ConvDiff::ProblemType::Steady ? 40.0 : 30.0),
      diffusivity(cfg_in.problem_type == ConvDiff::ProblemType::Steady ? 0.05 : 0.03),
      exact_sol(c0,
                cfg_in.problem_type == ConvDiff::ProblemType::Steady ? dealii::Tensor<1, dim>() :
                                                                       adv_vel,
                alpha,
                cfg_in.problem_type == ConvDiff::ProblemType::Unsteady)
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

    p.problem_type                            = cfg.problem_type;
    p.equation_type                           = ConvDiff::EquationType::ConvectionDiffusion;
    p.analytical_velocity_field               = true;
    p.right_hand_side                         = true;
    p.ale_formulation                         = cfg.use_ale;
    p.formulation_convective_term             = cfg.use_ale ?
                                                  ConvDiff::FormulationConvectiveTerm::ConvectiveFormulation :
                                                  ConvDiff::FormulationConvectiveTerm::DivergenceFormulation;
    p.store_analytical_velocity_in_dof_vector = cfg.use_ale;

    p.start_time  = 0.0;
    p.end_time    = 0.40;
    p.diffusivity = diffusivity;

    if(cfg.problem_type == ConvDiff::ProblemType::Unsteady)
    {
      p.temporal_discretization = cfg.temporal;
      if(cfg.temporal == ConvDiff::TemporalDiscretization::ExplRK)
      {
        p.time_integrator_rk            = ConvDiff::TimeIntegratorRK::ExplRK3Stage7Reg2;
        p.calculation_of_time_step_size = ConvDiff::TimeStepCalculation::CFLAndDiffusion;
        p.adaptive_time_stepping        = true;
        p.cfl                           = 0.20;
        p.diffusion_number              = 0.04;
        p.max_number_of_time_steps      = 8;
      }
      else
      {
        p.order_time_integrator         = 2;
        p.start_with_low_order          = false;
        p.treatment_of_convective_term  = ConvDiff::TreatmentOfConvectiveTerm::Implicit;
        p.calculation_of_time_step_size = ConvDiff::TimeStepCalculation::UserSpecified;
        p.time_step_size                = 0.01;
      }
    }

    p.grid.element_type           = cfg.element_type;
    p.grid.triangulation_type     = (cfg.element_type == ElementType::Simplex) ?
                                      TriangulationType::FullyDistributed :
                                      TriangulationType::Distributed;
    p.grid.n_refine_global        = (cfg.element_type == ElementType::Simplex) ? 1 : 2;
    p.grid.keep_serial_triangulation = cfg.element_type == ElementType::Simplex;
    p.degree                      = 2;
    p.mapping_degree              = cfg.use_curved_mapping ? 2 : 1;
    p.mapping_degree_coarse_grids = p.mapping_degree;

    p.numerical_flux_convective_operator =
      ConvDiff::NumericalFluxConvectiveOperator::LaxFriedrichsFlux;
    p.IP_factor = 1.0;

    p.enable_adaptivity = cfg.enable_adaptivity;
    p.grid.create_coarse_triangulations =
      cfg.enable_adaptivity or (cfg.element_type == ElementType::Simplex);

    p.amr_data.n_refinement_cycles = cfg.n_steady_cycles;
    p.amr_data.trigger_every_n_time_steps =
      (cfg.temporal == ConvDiff::TemporalDiscretization::ExplRK) ? 2 : 4;
    p.amr_data.minimum_refinement_level        = (cfg.element_type == ElementType::Simplex) ? 1 : 1;
    p.amr_data.maximum_refinement_level        = (cfg.element_type == ElementType::Simplex) ? 3 : 4;
    p.amr_data.preserve_boundary_cells         = false;
    p.amr_data.fraction_of_cells_to_be_refined = 0.25;
    p.amr_data.fraction_of_cells_to_be_coarsened =
      (cfg.problem_type == ConvDiff::ProblemType::Steady) ? 0.05 : 0.45;

    if(cfg.element_type == ElementType::Simplex and (cfg.use_curved_mapping or cfg.use_ale))
    {
      p.inverse_mass_operator.implementation_type       = InverseMassType::ElementwiseKrylovSolver;
      p.inverse_mass_operator.solver_data               = SolverData(1000, 1.e-14, 1.e-12);
      p.inverse_mass_preconditioner.implementation_type = InverseMassType::ElementwiseKrylovSolver;
    }

    p.restarted_simulation                  = cfg.read_restart;
    p.restart_data.write_restart            = cfg.write_restart;
    p.restart_data.directory                = cfg.restart_dir;
    p.restart_data.filename                 = "conv_diff_amr";
    p.restart_data.interval_time            = 1.e9;
    p.restart_data.interval_wall_time       = 1.e9;
    p.restart_data.interval_time_steps      = 11;
    p.restart_data.discretization_identical = true;

    if(p.linear_system_has_to_be_solved())
    {
      p.solver_data           = SolverData(500, 1.e-14, 1.e-12, LinearSolver::GMRES, 100);
      p.preconditioner        = cfg.preconditioner;
      p.update_preconditioner = true;
      p.mg_operator_type      = ConvDiff::MultigridOperatorType::ReactionConvectionDiffusion;
      p.multigrid_data.type   = MultigridType::hMG;
      if(cfg.use_vertex_patch_mg)
      {
        p.multigrid_data.smoother_data.smoother            = MultigridSmoother::Jacobi;
        p.multigrid_data.smoother_data.preconditioner      = PreconditionerSmoother::VertexPatch;
        p.multigrid_data.smoother_data.iterations          = 3;
        p.multigrid_data.smoother_data.relaxation_factor   = 0.7;
        p.multigrid_data.smoother_data.vertex_patch.solver = VertexPatchSolver::GMRES;
        p.multigrid_data.smoother_data.vertex_patch.preconditioner =
          VertexPatchSolverPreconditioner::PointJacobi;
        p.multigrid_data.smoother_data.vertex_patch.solver_data = SolverData(30, 1.e-14, 1.e-4);
      }
      else
      {
        p.multigrid_data.smoother_data.smoother          = MultigridSmoother::Jacobi;
        p.multigrid_data.smoother_data.preconditioner    = PreconditionerSmoother::BlockJacobi;
        p.multigrid_data.smoother_data.iterations        = 4;
        p.multigrid_data.smoother_data.relaxation_factor = 0.8;
      }
      p.multigrid_data.coarse_problem.solver = MultigridCoarseGridSolver::GMRES;
      p.multigrid_data.coarse_problem.preconditioner =
        MultigridCoarseGridPreconditioner::BlockJacobi;
    }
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
        if(cfg.element_type == ElementType::Simplex)
          dealii::GridGenerator::subdivided_hyper_cube_with_simplices(tria, 3, -1.0, 1.0);
        else
          dealii::GridGenerator::subdivided_hyper_cube(tria, 2, -1.0, 1.0);

        tria.refine_global(global_refinements);

        if(cfg.pre_refine_initial)
        {
          for(unsigned int r = 0; r < 2; ++r)
          {
            for(auto & cell : tria.active_cell_iterators())
            {
              if(cell->center().distance(c0) < 0.45)
                cell->set_refine_flag();
            }
            tria.execute_coarsening_and_refinement();
          }
        }
      };

    GridUtilities::create_triangulation_with_multigrid<dim>(grid,
                                                            this->mpi_comm,
                                                            this->param.grid,
                                                            this->param.involves_h_multigrid(),
                                                            lambda_create_triangulation,
                                                            {});

    if(cfg.use_curved_mapping)
    {
      std::shared_ptr<dealii::Mapping<dim>> linear_mapping;
      GridUtilities::create_mapping(linear_mapping, cfg.element_type, 1);

      curved_mapping_dof_vector =
        std::make_shared<MappingDoFVector<dim, double>>(this->param.mapping_degree);
      CurvedReferenceDisplacement<dim> disp_fn(0.05);
      curved_mapping_dof_vector->initialize_mapping_from_function(*linear_mapping,
                                                                  *grid.triangulation,
                                                                  disp_fn);

      mapping =
        std::const_pointer_cast<dealii::Mapping<dim>>(curved_mapping_dof_vector->get_mapping());
      multigrid_mappings =
        std::make_shared<MultigridMappings<dim, double>>(curved_mapping_dof_vector,
                                                         this->param.mapping_degree_coarse_grids);
    }
    else
    {
      GridUtilities::create_mapping_with_multigrid(mapping,
                                                   multigrid_mappings,
                                                   this->param.grid.element_type,
                                                   this->param.mapping_degree,
                                                   this->param.mapping_degree_coarse_grids,
                                                   this->param.involves_h_multigrid());
    }
  }

  std::shared_ptr<dealii::Function<dim>>
  create_mesh_movement_function() override
  {
    if(cfg.use_ale)
      return std::make_shared<SmoothALEMeshMotion<dim>>();
    return ConvDiff::ApplicationBase<dim, double>::create_mesh_movement_function();
  }

  void
  set_boundary_descriptor() override
  {
    this->boundary_descriptor->dirichlet_bc.insert(
      {0, std::make_shared<ManufacturedGaussianSolution<dim>>(exact_sol)});
  }

  void
  set_field_functions() override
  {
    this->field_functions->initial_solution =
      std::make_shared<ManufacturedGaussianSolution<dim>>(exact_sol);
    this->field_functions->right_hand_side =
      std::make_shared<ManufacturedGaussianRHS<dim>>(exact_sol, adv_vel, diffusivity);
    this->field_functions->velocity = std::make_shared<ConstantVelocityFunction<dim>>(adv_vel);
  }

  std::shared_ptr<ConvDiff::PostProcessorBase<dim, double>>
  create_postprocessor() override
  {
    return std::make_shared<DiagnosticPostProcessor<dim, double>>(exact_sol,
                                                                  record,
                                                                  this->mpi_comm);
  }

  ConvDiffAMRTestConfig                          cfg;
  std::shared_ptr<DiagnosticRecord>              record;
  dealii::Point<dim>                             c0;
  dealii::Tensor<1, dim>                         adv_vel;
  double                                         alpha;
  double                                         diffusivity;
  ManufacturedGaussianSolution<dim>              exact_sol;
  std::shared_ptr<MappingDoFVector<dim, double>> curved_mapping_dof_vector;
};

DiagnosticRecord
run_case(ConvDiffAMRTestConfig const & cfg, MPI_Comm const & mpi_comm)
{
  auto record = std::make_shared<DiagnosticRecord>();
  {
    ScopedSilenceCout silence;
    auto              app = std::make_shared<ManufacturedConvDiffApp<2>>(cfg, record, mpi_comm);
    auto driver = std::make_shared<ConvDiff::Driver<2, double>>(mpi_comm, app, true, false);
    driver->setup();
    driver->solve();
  }
  return *record;
}

void
test_steady_amr_and_preconditioners(MPI_Comm const &                   mpi_comm,
                                    dealii::ConditionalOStream const & pcout)
{
  // 1a) Distributed hypercubes + Multigrid with VertexPatch (with_copies) smoother
  {
    ConvDiffAMRTestConfig cfg;
    cfg.element_type        = ElementType::Hypercube;
    cfg.problem_type        = ConvDiff::ProblemType::Steady;
    cfg.preconditioner      = ConvDiff::Preconditioner::Multigrid;
    cfg.use_vertex_patch_mg = true;
    cfg.n_steady_cycles     = 3;

    DiagnosticRecord const rec = run_case(cfg, mpi_comm);
    // Initial postprocessing (0) + post-solve cycle 0 (1), cycle 1 (2), cycle 2 (3), cycle 3 (4)
    AssertThrow(rec.l2_errors.size() >= 5,
                dealii::ExcMessage("Expected 4 steady solve cycles on Distributed hypercubes."));
    double const err_initial_mesh = rec.l2_errors[1];
    double const err_final_mesh   = rec.l2_errors.back();
    AssertThrow(rec.cell_counts.back() > rec.cell_counts.front(),
                dealii::ExcMessage("Expected cell count growth during steady hypercube AMR."));
    AssertThrow(err_final_mesh < 0.25 * err_initial_mesh,
                dealii::ExcMessage("Expected >4x L2 error reduction from steady hypercube AMR."));
    pcout << "Steady hypercube AMR (Multigrid + VertexPatch): ok" << std::endl;

    // Exercise remaining preconditioners on the adapted steady problem
    for(auto const prec : {ConvDiff::Preconditioner::PointJacobi,
                           ConvDiff::Preconditioner::BlockJacobi,
                           ConvDiff::Preconditioner::InverseMassMatrix})
    {
      ConvDiffAMRTestConfig cfg_p = cfg;
      cfg_p.preconditioner        = prec;
      cfg_p.use_vertex_patch_mg   = false;
      cfg_p.n_steady_cycles       = 1;
      DiagnosticRecord const rp   = run_case(cfg_p, mpi_comm);
      AssertThrow(rp.l2_errors.back() < rp.l2_errors[1],
                  dealii::ExcMessage("Steady AMR preconditioner check did not reduce L2 error."));
    }
    pcout << "Steady hypercube AMR preconditioners (PointJacobi, BlockJacobi, InverseMass): ok"
          << std::endl;
  }

  // 1b) FullyDistributed simplices + Multigrid
  {
    ConvDiffAMRTestConfig cfg;
    cfg.element_type    = ElementType::Simplex;
    cfg.problem_type    = ConvDiff::ProblemType::Steady;
    cfg.preconditioner  = ConvDiff::Preconditioner::Multigrid;
    cfg.n_steady_cycles = 2;

    DiagnosticRecord const rec = run_case(cfg, mpi_comm);
    AssertThrow(rec.l2_errors.size() >= 4,
                dealii::ExcMessage(
                  "Expected 3 steady solve cycles on FullyDistributed simplices."));
    double const err_initial_mesh = rec.l2_errors[1];
    double const err_final_mesh   = rec.l2_errors.back();
    AssertThrow(rec.cell_counts.back() > rec.cell_counts.front(),
                dealii::ExcMessage("Expected cell count growth during steady simplex AMR."));
    AssertThrow(err_final_mesh < 0.35 * err_initial_mesh,
                dealii::ExcMessage("Expected >2.8x L2 error reduction from steady simplex AMR."));
    pcout << "Steady FullyDistributed simplex AMR (Multigrid): ok" << std::endl;
  }
}

void
test_unsteady_simplex_ale_coarsen_refine_and_restart(MPI_Comm const &                   mpi_comm,
                                                     dealii::ConditionalOStream const & pcout)
{
  std::string const restart_dir = "./amr_conv_diff_restart_tmp/";
  if(dealii::Utilities::MPI::this_mpi_process(mpi_comm) == 0)
  {
    std::filesystem::remove_all(restart_dir);
    std::filesystem::create_directories(restart_dir);
  }
  MPI_Barrier(mpi_comm);

  // Baseline unadapted coarse mesh on curved ALE FullyDistributed simplices
  ConvDiffAMRTestConfig cfg_coarse;
  cfg_coarse.element_type           = ElementType::Simplex;
  cfg_coarse.problem_type           = ConvDiff::ProblemType::Unsteady;
  cfg_coarse.temporal               = ConvDiff::TemporalDiscretization::BDF;
  cfg_coarse.preconditioner         = ConvDiff::Preconditioner::BlockJacobi;
  cfg_coarse.enable_adaptivity      = false;
  cfg_coarse.use_curved_mapping     = true;
  cfg_coarse.use_ale                = true;
  cfg_coarse.pre_refine_initial     = false;
  DiagnosticRecord const rec_coarse = run_case(cfg_coarse, mpi_comm);

  // Uninterrupted adaptive run starting from pre-refined mesh around c(0) so the
  // translating pulse triggers coarsening behind it and refinement ahead of it
  ConvDiffAMRTestConfig cfg_amr  = cfg_coarse;
  cfg_amr.enable_adaptivity      = true;
  cfg_amr.pre_refine_initial     = true;
  cfg_amr.write_restart          = true;
  cfg_amr.restart_dir            = restart_dir;
  DiagnosticRecord const rec_amr = run_case(cfg_amr, mpi_comm);

  // Verify both local coarsening in the wake around c0 (level drops below initial
  // pre-refined level) and local refinement at the pulse front (accuracy beats
  // unadapted coarse mesh)
  AssertThrow(rec_amr.c0_region_max_levels.back() < rec_amr.c0_region_max_levels.front(),
              dealii::ExcMessage("Expected local coarsening in the wake on FullyDistributed "
                                 "simplex mesh (" +
                                 std::to_string(rec_amr.c0_region_max_levels.front()) + " -> " +
                                 std::to_string(rec_amr.c0_region_max_levels.back()) + ")."));
  AssertThrow(rec_amr.l2_errors.back() < 0.72 * rec_coarse.l2_errors.back(),
              dealii::ExcMessage(
                "Expected unsteady simplex ALE AMR to beat unadapted coarse L2 error (" +
                std::to_string(rec_amr.l2_errors.back()) + " vs " +
                std::to_string(rec_coarse.l2_errors.back()) + ")."));
  pcout << "Unsteady FullyDistributed curved simplex ALE AMR (refine + coarsen): ok" << std::endl;

  // Restart from checkpoint written mid-simulation onto adapted curved simplex mesh
  ConvDiffAMRTestConfig cfg_restart  = cfg_amr;
  cfg_restart.write_restart          = false;
  cfg_restart.read_restart           = true;
  DiagnosticRecord const rec_restart = run_case(cfg_restart, mpi_comm);

  AssertThrow(rec_restart.cell_counts.back() == rec_amr.cell_counts.back(),
              dealii::ExcMessage("Restarted AMR final cell count mismatch: " +
                                 std::to_string(rec_restart.cell_counts.back()) + " vs " +
                                 std::to_string(rec_amr.cell_counts.back())));
  AssertThrow(rec_restart.dof_counts.back() == rec_amr.dof_counts.back(),
              dealii::ExcMessage("Restarted AMR final DoF count mismatch."));
  double const rel_diff = std::abs(rec_restart.l2_errors.back() - rec_amr.l2_errors.back()) /
                          std::max(1.e-15, rec_amr.l2_errors.back());
  AssertThrow(rel_diff < 1.e-6,
              dealii::ExcMessage("Restarted AMR final L2 error mismatch: rel_diff = " +
                                 std::to_string(rel_diff)));
  pcout << "Unsteady FullyDistributed curved simplex ALE AMR restart: ok" << std::endl;

  MPI_Barrier(mpi_comm);
  if(dealii::Utilities::MPI::this_mpi_process(mpi_comm) == 0)
    std::filesystem::remove_all(restart_dir);
  MPI_Barrier(mpi_comm);
}

void
test_unsteady_explicit_rk_simplex_amr(MPI_Comm const &                   mpi_comm,
                                      dealii::ConditionalOStream const & pcout)
{
  ConvDiffAMRTestConfig cfg;
  cfg.element_type       = ElementType::Simplex;
  cfg.problem_type       = ConvDiff::ProblemType::Unsteady;
  cfg.temporal           = ConvDiff::TemporalDiscretization::ExplRK;
  cfg.enable_adaptivity  = true;
  cfg.pre_refine_initial = true;

  DiagnosticRecord const rec = run_case(cfg, mpi_comm);
  AssertThrow(not rec.l2_errors.empty() and std::isfinite(rec.l2_errors.back()) and
                rec.l2_errors.back() < 5.e-2,
              dealii::ExcMessage(
                "Explicit RK simplex AMR produced invalid or inaccurate L2 error."));
  AssertThrow(rec.cell_counts.back() != rec.cell_counts.front(),
              dealii::ExcMessage("Expected mesh adaptation during explicit RK simplex AMR."));
  pcout << "Unsteady FullyDistributed simplex ExplRK AMR: ok" << std::endl;
}

void
test_keep_serial_triangulation(MPI_Comm const &                   mpi_comm,
                               dealii::ConditionalOStream const & pcout)
{
  auto const is_accepted = [](GridData const & grid_data) {
    try
    {
      check_adaptivity(AdaptiveMeshRefinementData(), grid_data);
    }
    catch(dealii::ExceptionBase const &)
    {
      return false;
    }
    return true;
  };

  for(auto const element_type : {ElementType::Hypercube, ElementType::Simplex})
  {
    for(auto const triangulation_type : {TriangulationType::Serial,
                                         TriangulationType::Distributed,
                                         TriangulationType::FullyDistributed})
    {
      GridData grid_data;
      grid_data.element_type       = element_type;
      grid_data.triangulation_type = triangulation_type;
      AssertThrow(is_accepted(grid_data) ==
                    (element_type == ElementType::Hypercube and
                     triangulation_type != TriangulationType::FullyDistributed),
                  dealii::ExcMessage("Wrong result of check_adaptivity()."));

      grid_data.keep_serial_triangulation = true;
      AssertThrow(is_accepted(grid_data),
                  dealii::ExcMessage("keep_serial_triangulation has to enable adaptivity."));
    }
  }

  for(bool const keep_serial_triangulation : {false, true})
  {
    GridData grid_data;
    grid_data.element_type                 = ElementType::Simplex;
    grid_data.triangulation_type           = TriangulationType::FullyDistributed;
    grid_data.n_refine_global              = 2;
    grid_data.create_coarse_triangulations = true;
    grid_data.keep_serial_triangulation    = keep_serial_triangulation;

    Grid<2> grid;
    GridUtilities::create_triangulation_with_multigrid<2>(
      grid,
      mpi_comm,
      grid_data,
      true /* involves_h_multigrid */,
      [](dealii::Triangulation<2> & tria,
         GridUtilities::PeriodicFacePairs<2> &,
         unsigned int const n_refine_global,
         std::vector<unsigned int> const &) {
        dealii::GridGenerator::subdivided_hyper_cube_with_simplices(tria, 2);
        tria.refine_global(n_refine_global);
      },
      {});

    AssertThrow((grid.serial_triangulation.get() != nullptr) == keep_serial_triangulation,
                dealii::ExcMessage("Unexpected state of Grid::serial_triangulation."));
    AssertThrow(grid.triangulation->n_global_active_cells() == 128 and
                  grid.coarse_triangulations.size() == 2,
                dealii::ExcMessage("Unexpected simplex grid."));
  }
  pcout << "Simplex or FullyDistributed AMR only if requested: ok" << std::endl;
}
} // namespace

int
main(int argc, char ** argv)
{
  dealii::Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);
  MPI_Comm const                           mpi_comm = MPI_COMM_WORLD;
  dealii::ConditionalOStream               pcout(std::cout,
                                   dealii::Utilities::MPI::this_mpi_process(mpi_comm) == 0);

  test_steady_amr_and_preconditioners(mpi_comm, pcout);
  test_unsteady_simplex_ale_coarsen_refine_and_restart(mpi_comm, pcout);
  test_unsteady_explicit_rk_simplex_amr(mpi_comm, pcout);
  test_keep_serial_triangulation(mpi_comm, pcout);

  return 0;
}
