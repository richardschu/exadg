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
 * Verification of h-adaptivity (local refinement and coarsening) in the
 * fluid-structure interaction module:
 *  1. Analytical 2D Piston FSI benchmark (Serino et al., JCP 399, 2019) under
 *     dynamic non-matching interface refinement/coarsening across Partitioned
 *     IQN-ILS, Monolithic Mode 1 (ImplicitPressureStructure + BDFDualSplitting),
 *     and Monolithic Mode 2 (MonolithicSchurSolver + BDFCoupledSolution).
 *  2. Higher-order curved MappingDoFVector(2) wavy FSI interface on 2-rank
 *     FullyDistributed simplices with local coarsening in the wake and local
 *     refinement at the front of a translating pulse, verifying pulled-back
 *     mapped interface point matching (with strict geometric tolerance smaller
 *     than the ALE deformation), immediate interface data refresh, and mid-run
 *     FSI AMR restart.
 *  3. Interior-only AMR (preserve_boundary_cells = true), verifying that no
 *     extra geometric point searches or ALE pull-backs occur when no face on
 *     the FSI interface changes, and that the interface coupling rebound by
 *     CellId gives the same points and values as a fresh point search.
 */

// C/C++
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <vector>

// deal.II
#include <deal.II/base/function.h>
#include <deal.II/base/mpi.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/numerics/vector_tools.h>

// ExaDG
#include <exadg/fluid_structure_interaction/driver.h>
#include <exadg/fluid_structure_interaction/user_interface/application_base.h>
#include <exadg/functions_and_boundary_conditions/container_interface_data.h>
#include <exadg/functions_and_boundary_conditions/interface_coupling.h>
#include <exadg/grid/mapping_deformation_poisson.h>
#include <exadg/grid/mapping_dof_vector.h>
#include <exadg/operators/quadrature.h>

using namespace ExaDG;

namespace
{
dealii::types::boundary_id constexpr BID_FSI     = 0;
dealii::types::boundary_id constexpr BID_LATERAL = 1;
dealii::types::boundary_id constexpr BID_OUTER   = 2;

double constexpr L_DOM = 1.0;
double constexpr H_DOM = 0.5;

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

struct PistonAnalytical
{
  double density_fluid     = 1.0;
  double viscosity         = 0.1;
  double density_structure = 50.0;
  double youngs_modulus    = 2.0e3;
  double poissons_ratio    = 0.3;
  double amplitude         = 0.004;
  double omega             = dealii::numbers::PI;

  double
  p_wave_modulus() const
  {
    return youngs_modulus * (1.0 - poissons_ratio) /
           ((1.0 + poissons_ratio) * (1.0 - 2.0 * poissons_ratio));
  }

  double
  wave_number() const
  {
    return omega / std::sqrt(p_wave_modulus() / density_structure);
  }

  double
  alpha() const
  {
    return amplitude / (2.0 * std::sin(wave_number() * H_DOM));
  }

  double
  disp_s(double const Y, double const t) const
  {
    return 2.0 * alpha() * std::sin(omega * t) * std::sin(wave_number() * (Y + H_DOM));
  }

  double
  vel_s(double const Y, double const t) const
  {
    return 2.0 * alpha() * omega * std::cos(omega * t) * std::sin(wave_number() * (Y + H_DOM));
  }

  double
  disp_i(double const t) const
  {
    return amplitude * std::sin(omega * t);
  }

  double
  vel_f(double const t) const
  {
    return amplitude * omega * std::cos(omega * t);
  }

  double
  acc_f(double const t) const
  {
    return -amplitude * omega * omega * std::sin(omega * t);
  }

  double
  kin_pressure_f(double const y, double const t) const
  {
    double const k   = wave_number();
    double const p_i = -p_wave_modulus() * 2.0 * alpha() * k * std::sin(omega * t) *
                       std::cos(k * H_DOM);
    return (p_i - density_fluid * acc_f(t) * (y - disp_i(t))) / density_fluid;
  }
};

template<int dim>
class PistonFluidVel : public dealii::Function<dim>
{
public:
  explicit PistonFluidVel(PistonAnalytical const & d_in)
    : dealii::Function<dim>(dim, 0.0), d(d_in)
  {
  }

  double
  value(dealii::Point<dim> const & /*p*/, unsigned int const component = 0) const override
  {
    return component == 1 ? d.vel_f(this->get_time()) : 0.0;
  }

private:
  PistonAnalytical d;
};

template<int dim>
class PistonFluidPres : public dealii::Function<dim>
{
public:
  explicit PistonFluidPres(PistonAnalytical const & d_in)
    : dealii::Function<dim>(1, 0.0), d(d_in)
  {
  }

  double
  value(dealii::Point<dim> const & p, unsigned int const /*component*/ = 0) const override
  {
    return d.kin_pressure_f(p[1], this->get_time());
  }

private:
  PistonAnalytical d;
};

template<int dim>
class PistonStructDisp : public dealii::Function<dim>
{
public:
  explicit PistonStructDisp(PistonAnalytical const & d_in)
    : dealii::Function<dim>(dim, 0.0), d(d_in)
  {
  }

  double
  value(dealii::Point<dim> const & p, unsigned int const component = 0) const override
  {
    return component == 1 ? d.disp_s(p[1], this->get_time()) : 0.0;
  }

private:
  PistonAnalytical d;
};

template<int dim>
class PistonStructVel : public dealii::Function<dim>
{
public:
  explicit PistonStructVel(PistonAnalytical const & d_in)
    : dealii::Function<dim>(dim, 0.0), d(d_in)
  {
  }

  double
  value(dealii::Point<dim> const & p, unsigned int const component = 0) const override
  {
    return component == 1 ? d.vel_s(p[1], this->get_time()) : 0.0;
  }

private:
  PistonAnalytical d;
};

// Quadratic P2 wavy displacement shared by fluid and structure at Y = 0 so
// multi-level simplex coarsen-then-refine cycles are path-independent and the
// undeformed FSI interface is a genuine curved quadratic arc y = A * x * (1-x).
template<int dim>
class WavyInterfaceDeformation : public dealii::Function<dim>
{
public:
  explicit WavyInterfaceDeformation(double const amp_in)
    : dealii::Function<dim>(dim, 0.0), amp(amp_in)
  {
  }

  double
  value(dealii::Point<dim> const & p, unsigned int const component = 0) const override
  {
    return (component == 1) ? (amp * p[0] * (L_DOM - p[0])) : 0.0;
  }

private:
  double amp;
};

template<int dim>
class TranslatingPulseForce : public dealii::Function<dim>
{
public:
  TranslatingPulseForce(double const x0_in,
                        double const vx_in,
                        double const y_center_in,
                        double const amp_in,
                        double const width_in)
    : dealii::Function<dim>(dim, 0.0),
      x0(x0_in),
      vx(vx_in),
      yc(y_center_in),
      amp(amp_in),
      width(width_in)
  {
  }

  double
  value(dealii::Point<dim> const & p, unsigned int const component = 0) const override
  {
    if(component != 1)
      return 0.0;
    double const t  = this->get_time();
    double const xc = x0 + vx * t;
    double const dx = p[0] - xc;
    double const dy = p[1] - yc;
    double const r2 = (dx * dx + dy * dy) / (width * width);
    return amp * std::exp(-r2);
  }

private:
  double x0;
  double vx;
  double yc;
  double amp;
  double width;
};

enum class FSIScenario
{
  AnalyticalPiston,
  CurvedWavySimplexPulse,
  InteriorOnlyRebind
};

struct AMRFSIOptions
{
  FSIScenario                   scenario                = FSIScenario::AnalyticalPiston;
  FSI::CouplingScheme           coupling_scheme         = FSI::CouplingScheme::Partitioned;
  FSI::UpdateMethod             update_method           = FSI::UpdateMethod::Implicit;
  FSI::TractionTransfer         traction_transfer       = FSI::TractionTransfer::Residual;
  IncNS::TemporalDiscretization fluid_temporal          =
    IncNS::TemporalDiscretization::BDFCoupledSolution;
  IncNS::MeshMovementType       mesh_movement           = IncNS::MeshMovementType::Poisson;
  ElementType                   element_type            = ElementType::Hypercube;
  TriangulationType             triangulation_type      = TriangulationType::Distributed;
  unsigned int                  degree                  = 2;
  unsigned int                  mapping_degree          = 1;
  bool                          curved_wavy_interface   = false;
  bool                          preserve_boundary_cells = false;
  bool                          pre_refine_fluid        = false;
  bool                          pre_refine_structure    = false;
  bool                          write_restart           = false;
  bool                          read_restart            = false;
  std::string                   restart_dir             = "";
  double                        end_time                = 0.04;
  double                        dt                      = 0.01;
  unsigned int                  amr_interval            = 2;
  int                           min_level               = 1;
  int                           max_level               = 3;
  double                        frac_refine             = 0.25;
  double                        frac_coarsen            = 0.25;
  double                        geometric_tolerance     = 1.0e-9;
};

struct AMRFSIDiagnostics
{
  std::vector<dealii::types::global_cell_index> fluid_cells;
  std::vector<dealii::types::global_cell_index> structure_cells;
  int                                           fluid_wake_level  = 0;
  int                                           fluid_front_level = 0;
  double                                        err_u             = 0.0;
  double                                        err_p             = 0.0;
  double                                        err_d             = 0.0;
  double                                        final_u_l2        = 0.0;
  double                                        final_d_l2        = 0.0;
  double                                        max_disp_inf      = 0.0;
  unsigned long long                            searches_s2f      = 0;
  unsigned long long                            searches_s2ale    = 0;
  // maximum difference between the rebound interface coupling and a fresh one
  double                          rebind_point_diff = 0.0;
  double                          rebind_value_diff = 0.0;
  dealii::types::global_dof_index rebind_n_points   = 0;
};

template<int dim>
void
build_strip_mesh(dealii::Triangulation<dim> & tria,
                 ElementType const            element_type,
                 double const                 y_min,
                 double const                 y_max,
                 unsigned int const           global_refinements)
{
  auto const tag_boundaries = [](dealii::Triangulation<dim> & tr) {
    double const tol = 1.0e-10;
    for(auto & cell : tr.cell_iterators())
      for(unsigned int const f : cell->face_indices())
        if(cell->face(f)->at_boundary())
        {
          auto const c = cell->face(f)->center();
          if(std::abs(c[0]) < tol or std::abs(c[0] - L_DOM) < tol)
            cell->face(f)->set_boundary_id(BID_LATERAL);
          else if(std::abs(c[1]) < tol)
            cell->face(f)->set_boundary_id(BID_FSI);
          else
            cell->face(f)->set_boundary_id(BID_OUTER);
        }
  };

  if(element_type == ElementType::Simplex)
  {
    dealii::Triangulation<dim> hex_tria;
    dealii::GridGenerator::subdivided_hyper_rectangle(hex_tria,
                                                      {4u, 2u},
                                                      dealii::Point<dim>(0.0, y_min),
                                                      dealii::Point<dim>(L_DOM, y_max));
    dealii::GridGenerator::convert_hypercube_to_simplex_mesh(hex_tria, tria);
    tag_boundaries(tria);
  }
  else
  {
    dealii::GridGenerator::subdivided_hyper_rectangle(tria,
                                                      {4u, 2u},
                                                      dealii::Point<dim>(0.0, y_min),
                                                      dealii::Point<dim>(L_DOM, y_max));
    tag_boundaries(tria);
  }

  if(global_refinements > 0)
    tria.refine_global(global_refinements);
}

template<int dim, typename Number>
class TestFluidFSIApp : public FluidFSI::ApplicationBase<dim, Number>
{
public:
  TestFluidFSIApp(AMRFSIOptions const &    opt_in,
                  PistonAnalytical const & piston_in,
                  MPI_Comm const &         comm_in)
    : FluidFSI::ApplicationBase<dim, Number>("", comm_in), opt(opt_in), piston(piston_in)
  {
  }

  void
  parse_parameters() override
  {
  }

private:
  void
  set_parameters() override
  {
    using namespace IncNS;
    Parameters & p = this->param;

    p.problem_type                   = ProblemType::Unsteady;
    p.equation_type                  = EquationType::NavierStokes;
    p.formulation_viscous_term       = FormulationViscousTerm::LaplaceFormulation;
    p.formulation_convective_term    = FormulationConvectiveTerm::ConvectiveFormulation;
    p.use_outflow_bc_convective_term = true;
    p.right_hand_side                = (opt.scenario != FSIScenario::AnalyticalPiston);

    p.ale_formulation                     = true;
    p.mesh_movement_type                  = opt.mesh_movement;
    p.neumann_with_variable_normal_vector = false;

    p.start_time = 0.0;
    p.end_time   = opt.end_time;
    p.viscosity  = piston.viscosity;
    p.density    = piston.density_fluid;

    p.solver_type                  = SolverType::Unsteady;
    p.temporal_discretization      = opt.fluid_temporal;
    p.treatment_of_convective_term =
      (opt.fluid_temporal == TemporalDiscretization::BDFCoupledSolution) ?
        TreatmentOfConvectiveTerm::Implicit :
        TreatmentOfConvectiveTerm::Explicit;
    p.order_time_integrator         = 2;
    p.start_with_low_order          = not opt.read_restart;
    p.calculation_of_time_step_size = TimeStepCalculation::UserSpecified;
    p.time_step_size                = opt.dt;

    p.restarted_simulation = opt.read_restart;
    if(opt.write_restart or opt.read_restart)
    {
      p.restart_data.write_restart            = opt.write_restart;
      p.restart_data.directory                = opt.restart_dir;
      p.restart_data.filename                 = "fsi_amr_fluid";
      p.restart_data.interval_time            = 1.e9;
      p.restart_data.interval_wall_time       = 1.e9;
      p.restart_data.interval_time_steps      = 3;
      p.restart_data.discretization_identical = true;
    }

    p.grid.triangulation_type          = opt.triangulation_type;
    p.grid.element_type                = opt.element_type;
    p.grid.n_refine_global             = opt.min_level;
    p.grid.create_coarse_triangulations = true;

    p.mapping_degree              = opt.mapping_degree;
    p.mapping_degree_coarse_grids = 1;
    p.degree_u                    = opt.degree;
    p.degree_p                    = DegreePressure::MixedOrder;

    p.IP_formulation_viscous = InteriorPenaltyFormulation::SIPG;
    p.IP_factor_viscous      = (opt.element_type == ElementType::Simplex) ? 2.0 : 1.0;
    p.IP_factor_pressure     = (opt.element_type == ElementType::Simplex) ? 2.0 : 1.0;

    bool const is_split = (opt.fluid_temporal != TemporalDiscretization::BDFCoupledSolution);
    p.use_divergence_penalty                     = is_split;
    p.use_continuity_penalty                     = is_split;
    p.continuity_penalty_components              = ContinuityPenaltyComponents::Normal;
    p.continuity_penalty_use_boundary_data       = true;
    p.apply_penalty_terms_in_postprocessing_step = false;

    if(opt.element_type == ElementType::Simplex)
    {
      p.inverse_mass_operator.implementation_type       = InverseMassType::BlockMatrices;
      p.inverse_mass_preconditioner.implementation_type = InverseMassType::BlockMatrices;
    }

    p.enable_adaptivity                         = true;
    p.amr_data.trigger_every_n_time_steps       = opt.amr_interval;
    p.amr_data.minimum_refinement_level         = opt.min_level;
    p.amr_data.maximum_refinement_level         = opt.max_level;
    p.amr_data.preserve_boundary_cells          = opt.preserve_boundary_cells;
    p.amr_data.fraction_of_cells_to_be_refined  = opt.frac_refine;
    p.amr_data.fraction_of_cells_to_be_coarsened = opt.frac_coarsen;

    double const atol        = 1.e-14;
    double const rtol        = 1.e-9;
    double const atol_newton = 1.e-9;
    double const rtol_newton = 1.e-6;

    p.solver_data_pressure_poisson                = SolverData(1000, atol, rtol, LinearSolver::CG);
    p.preconditioner_pressure_poisson             = PreconditionerPressurePoisson::Multigrid;
    p.multigrid_data_pressure_poisson.type        = MultigridType::cphMG;
    p.multigrid_data_pressure_poisson.coarse_problem.solver = MultigridCoarseGridSolver::AMG;
    p.update_preconditioner_pressure_poisson      = true;

    p.solver_projection         = SolverProjection::CG;
    p.solver_data_projection    = SolverData(1000, atol, rtol, LinearSolver::CG);
    p.preconditioner_projection = PreconditionerProjection::InverseMassMatrix;

    p.newton_solver_data_momentum                      = Newton::SolverData(40, atol_newton, rtol_newton);
    p.solver_data_momentum                             = SolverData(500, atol, rtol, LinearSolver::FGMRES, 80);
    p.preconditioner_momentum                          = MomentumPreconditioner::Multigrid;
    p.multigrid_operator_type_momentum                 = MultigridOperatorType::ReactionDiffusion;
    p.multigrid_data_momentum.type                     = MultigridType::cphMG;
    p.multigrid_data_momentum.coarse_problem.solver    = MultigridCoarseGridSolver::AMG;
    p.update_preconditioner_momentum                   = true;

    p.newton_solver_data_coupled        = Newton::SolverData(40, atol_newton, rtol_newton);
    p.solver_data_coupled               = SolverData(500, atol, rtol, LinearSolver::FGMRES, 80);
    p.preconditioner_coupled            = PreconditionerCoupled::BlockTriangular;
    p.update_preconditioner_coupled     = true;
    p.preconditioner_velocity_block     = MomentumPreconditioner::Multigrid;
    p.multigrid_operator_type_velocity_block =
      MultigridOperatorType::ReactionConvectionDiffusion;
    p.multigrid_data_velocity_block.type                  = MultigridType::cphMG;
    p.multigrid_data_velocity_block.coarse_problem.solver =
      p.non_explicit_convective_problem() ? MultigridCoarseGridSolver::GMRES :
                                            MultigridCoarseGridSolver::CG;
    p.multigrid_data_velocity_block.coarse_problem.preconditioner =
      MultigridCoarseGridPreconditioner::AMG;
    if(opt.element_type == ElementType::Simplex)
    {
      p.multigrid_data_velocity_block.smoother_data.smoother = MultigridSmoother::GMRES;
      p.multigrid_data_velocity_block.smoother_data.preconditioner =
        PreconditionerSmoother::VertexPatch;
      p.multigrid_data_velocity_block.smoother_data.iterations = 3;
    }
    p.preconditioner_pressure_block     = SchurComplementPreconditioner::CahouetChabard;
    p.multigrid_data_pressure_block.type                  = MultigridType::cphMG;
    p.multigrid_data_pressure_block.coarse_problem.solver = MultigridCoarseGridSolver::AMG;
  }

  void
  create_grid(Grid<dim> &                                       grid,
              std::shared_ptr<dealii::Mapping<dim>> &           mapping,
              std::shared_ptr<MultigridMappings<dim, Number>> & multigrid_mappings) override
  {
    auto const lambda_create_tria = [&](dealii::Triangulation<dim, dim> & tria,
                                        std::vector<dealii::GridTools::PeriodicFacePair<
                                          typename dealii::Triangulation<dim>::cell_iterator>> &,
                                        unsigned int const global_refinements,
                                        std::vector<unsigned int> const &) {
      build_strip_mesh(tria, opt.element_type, 0.0, H_DOM, global_refinements);

      if(opt.pre_refine_fluid)
      {
        for(int step = 0; step < (opt.max_level - opt.min_level); ++step)
        {
          bool flagged = false;
          for(auto & cell : tria.active_cell_iterators())
          {
            if(not cell->is_locally_owned() or cell->level() >= opt.max_level)
              continue;
            bool const match =
              (opt.scenario == FSIScenario::AnalyticalPiston) ?
                (cell->center()[0] < 0.35 and cell->center()[1] < 0.25) :
                (cell->center().distance(dealii::Point<dim>(0.15, 0.05)) <
                 (step == 0 ? 0.18 : 0.11));
            if(match)
            {
              cell->set_refine_flag();
              flagged = true;
            }
          }
          if(dealii::Utilities::MPI::logical_or(flagged, this->mpi_comm))
            tria.execute_coarsening_and_refinement();
        }
      }
    };

    GridUtilities::create_triangulation_with_multigrid<dim>(grid,
                                                            this->mpi_comm,
                                                            this->param.grid,
                                                            true /* involves_h_multigrid */,
                                                            lambda_create_tria,
                                                            {});

    if(opt.curved_wavy_interface)
    {
      std::shared_ptr<dealii::Mapping<dim>> lin_map;
      GridUtilities::create_mapping(lin_map, opt.element_type, 1);

      WavyInterfaceDeformation<dim> wavy_fn(0.10);
      auto map_dof = std::make_shared<MappingDoFVector<dim, Number>>(opt.mapping_degree);
      map_dof->initialize_mapping_from_function(*lin_map, *grid.triangulation, wavy_fn);

      mapping            = std::const_pointer_cast<dealii::Mapping<dim>>(map_dof->get_mapping());
      multigrid_mappings = std::make_shared<MultigridMappings<dim, Number>>(
        map_dof, this->param.mapping_degree_coarse_grids);
    }
    else
    {
      GridUtilities::create_mapping_with_multigrid(mapping,
                                                   multigrid_mappings,
                                                   this->param.grid.element_type,
                                                   this->param.mapping_degree,
                                                   this->param.mapping_degree_coarse_grids,
                                                   true /* involves_h_multigrid */);
    }
  }

  void
  set_boundary_descriptor() override
  {
    auto & bd = this->boundary_descriptor;
    bd->velocity->dirichlet_cached_bc.insert(BID_FSI);
    bd->velocity->neumann_bc.insert(
      std::make_pair(BID_LATERAL, std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim)));
    if(opt.scenario == FSIScenario::AnalyticalPiston)
    {
      bd->velocity->dirichlet_bc.insert(
        std::make_pair(BID_OUTER, std::make_shared<PistonFluidVel<dim>>(piston)));
      bd->pressure->dirichlet_bc.insert(
        std::make_pair(BID_LATERAL, std::make_shared<PistonFluidPres<dim>>(piston)));
    }
    else
    {
      bd->velocity->dirichlet_bc.insert(
        std::make_pair(BID_OUTER, std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim)));
      bd->pressure->dirichlet_bc.insert(
        std::make_pair(BID_LATERAL, std::make_shared<dealii::Functions::ZeroFunction<dim>>(1)));
    }
    bd->pressure->neumann_bc.insert(BID_FSI);
    bd->pressure->neumann_bc.insert(BID_OUTER);
  }

  void
  set_field_functions() override
  {
    auto & ff = this->field_functions;
    if(opt.scenario == FSIScenario::AnalyticalPiston)
    {
      ff->initial_solution_velocity = std::make_shared<PistonFluidVel<dim>>(piston);
      ff->initial_solution_pressure = std::make_shared<PistonFluidPres<dim>>(piston);
      ff->analytical_solution_velocity = std::make_shared<PistonFluidVel<dim>>(piston);
      ff->analytical_solution_pressure = std::make_shared<PistonFluidPres<dim>>(piston);
      ff->right_hand_side = std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim);
    }
    else if(opt.scenario == FSIScenario::CurvedWavySimplexPulse)
    {
      ff->initial_solution_velocity = std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim);
      ff->initial_solution_pressure = std::make_shared<dealii::Functions::ZeroFunction<dim>>(1);
      ff->right_hand_side =
        std::make_shared<TranslatingPulseForce<dim>>(0.60, 4.0, 0.06, 12.0, 0.065);
    }
    else
    {
      ff->initial_solution_velocity = std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim);
      ff->initial_solution_pressure = std::make_shared<dealii::Functions::ZeroFunction<dim>>(1);
      ff->right_hand_side =
        std::make_shared<TranslatingPulseForce<dim>>(0.50, 0.0, 0.30, 6.0, 0.09);
    }
  }

  std::shared_ptr<IncNS::PostProcessorBase<dim, Number>>
  create_postprocessor() override
  {
    IncNS::PostProcessorData<dim> pp_data;
    return std::make_shared<IncNS::PostProcessor<dim, Number>>(pp_data, this->mpi_comm);
  }

  void
  set_parameters_ale_poisson() override
  {
    auto & p                 = this->ale_poisson_param;
    p.right_hand_side        = false;
    p.spatial_discretization = Poisson::SpatialDiscretization::CG;
    p.degree                 = this->param.mapping_degree;
    p.solver_data            = SolverData(2000, 1.e-12, 1.e-10, LinearSolver::CG);
    p.preconditioner         = Poisson::Preconditioner::Multigrid;
    p.multigrid_data.type                  = MultigridType::hMG;
    p.multigrid_data.coarse_problem.solver = MultigridCoarseGridSolver::AMG;
  }

  void
  set_boundary_descriptor_ale_poisson() override
  {
    auto & bd = this->ale_poisson_boundary_descriptor;
    bd->dirichlet_cached_bc.insert(BID_FSI);
    bd->neumann_bc.insert(
      std::make_pair(BID_LATERAL, std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim)));
    bd->dirichlet_bc.insert(
      std::make_pair(BID_OUTER, std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim)));
    bd->dirichlet_bc_component_mask.insert(std::make_pair(BID_OUTER, dealii::ComponentMask()));
  }

  void
  set_field_functions_ale_poisson() override
  {
    this->ale_poisson_field_functions->initial_solution =
      std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim);
    this->ale_poisson_field_functions->right_hand_side =
      std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim);
  }

  void
  set_parameters_ale_elasticity() override
  {
    auto & p              = this->ale_elasticity_param;
    p.problem_type        = Structure::ProblemType::Steady;
    p.body_force          = false;
    p.large_deformation   = false;
    p.pull_back_traction  = false;
    p.degree              = this->param.mapping_degree;
    p.solver_data         = SolverData(2000, 1.e-12, 1.e-10, LinearSolver::CG);
    p.preconditioner      = Structure::Preconditioner::Multigrid;
    p.multigrid_data.type                  = MultigridType::hMG;
    p.multigrid_data.coarse_problem.solver = MultigridCoarseGridSolver::AMG;
  }

  void
  set_boundary_descriptor_ale_elasticity() override
  {
    auto & bd = this->ale_elasticity_boundary_descriptor;
    bd->dirichlet_cached_bc.insert(BID_FSI);
    bd->dirichlet_bc.insert(
      std::make_pair(BID_LATERAL, std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim)));
    bd->dirichlet_bc_initial_acceleration.insert(
      std::make_pair(BID_LATERAL, std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim)));
    bd->dirichlet_bc_component_mask.insert(
      std::make_pair(BID_LATERAL, dealii::ComponentMask(std::vector<bool>{true, false})));

    bd->dirichlet_bc.insert(
      std::make_pair(BID_OUTER, std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim)));
    bd->dirichlet_bc_initial_acceleration.insert(
      std::make_pair(BID_OUTER, std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim)));
    bd->dirichlet_bc_component_mask.insert(std::make_pair(BID_OUTER, dealii::ComponentMask()));
  }

  void
  set_material_descriptor_ale_elasticity() override
  {
    this->ale_elasticity_material_descriptor->insert(std::make_pair(
      0,
      std::make_shared<Structure::StVenantKirchhoffData<dim>>(
        Structure::MaterialType::StVenantKirchhoff, 10.0, 0.3, Structure::Type2D::PlaneStrain)));
  }

  void
  set_field_functions_ale_elasticity() override
  {
    this->ale_elasticity_field_functions->right_hand_side =
      std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim);
    this->ale_elasticity_field_functions->initial_displacement =
      std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim);
    this->ale_elasticity_field_functions->initial_velocity =
      std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim);
  }

  AMRFSIOptions    opt;
  PistonAnalytical piston;
};

template<int dim, typename Number>
class TestStructureFSIApp : public StructureFSI::ApplicationBase<dim, Number>
{
public:
  TestStructureFSIApp(AMRFSIOptions const &    opt_in,
                      PistonAnalytical const & piston_in,
                      MPI_Comm const &         comm_in)
    : StructureFSI::ApplicationBase<dim, Number>("", comm_in), opt(opt_in), piston(piston_in)
  {
  }

  void
  parse_parameters() override
  {
  }

private:
  void
  set_parameters() override
  {
    using namespace Structure;
    Parameters & p = this->param;

    p.problem_type         = ProblemType::Unsteady;
    p.body_force           = (opt.scenario != FSIScenario::AnalyticalPiston);
    p.pull_back_body_force = false;
    p.large_deformation    = false;
    p.pull_back_traction   = false;
    p.density              = piston.density_structure;

    p.start_time      = 0.0;
    p.end_time        = opt.end_time;
    p.time_step_size  = opt.dt;
    p.gen_alpha_type  = GenAlphaType::GenAlpha;
    p.spectral_radius = 0.0;

    p.restarted_simulation = opt.read_restart;
    if(opt.write_restart or opt.read_restart)
    {
      p.restart_data.write_restart            = opt.write_restart;
      p.restart_data.directory                = opt.restart_dir;
      p.restart_data.filename                 = "fsi_amr_structure";
      p.restart_data.interval_time            = 1.e9;
      p.restart_data.interval_wall_time       = 1.e9;
      p.restart_data.interval_time_steps      = 3;
      p.restart_data.discretization_identical = true;
    }

    p.grid.triangulation_type          = opt.triangulation_type;
    p.grid.element_type                = opt.element_type;
    p.grid.n_refine_global             = opt.min_level;
    p.grid.create_coarse_triangulations = true;

    p.mapping_degree              = opt.mapping_degree;
    p.mapping_degree_coarse_grids = 1;
    p.degree                      = opt.degree;

    p.enable_adaptivity                         = true;
    p.amr_data.trigger_every_n_time_steps       = opt.amr_interval;
    p.amr_data.minimum_refinement_level         = opt.min_level;
    p.amr_data.maximum_refinement_level         = opt.max_level;
    p.amr_data.preserve_boundary_cells          = opt.preserve_boundary_cells;
    p.amr_data.fraction_of_cells_to_be_refined  = opt.frac_refine;
    p.amr_data.fraction_of_cells_to_be_coarsened = opt.frac_coarsen;

    p.newton_solver_data        = Newton::SolverData(40, 1.e-9, 1.e-6);
    p.solver_data               = SolverData(2000, 1.e-14, 1.e-9, LinearSolver::CG);
    p.preconditioner            = Preconditioner::Multigrid;
    p.multigrid_data.type                  = MultigridType::hMG;
    p.multigrid_data.coarse_problem.solver = MultigridCoarseGridSolver::AMG;
    p.update_preconditioner                = true;
  }

  void
  create_grid(Grid<dim> &                                       grid,
              std::shared_ptr<dealii::Mapping<dim>> &           mapping,
              std::shared_ptr<MultigridMappings<dim, Number>> & multigrid_mappings) override
  {
    auto const lambda_create_tria = [&](dealii::Triangulation<dim, dim> & tria,
                                        std::vector<dealii::GridTools::PeriodicFacePair<
                                          typename dealii::Triangulation<dim>::cell_iterator>> &,
                                        unsigned int const global_refinements,
                                        std::vector<unsigned int> const &) {
      build_strip_mesh(tria, opt.element_type, -H_DOM, 0.0, global_refinements);

      if(opt.pre_refine_structure)
      {
        for(int step = 0; step < (opt.max_level - opt.min_level); ++step)
        {
          bool flagged = false;
          for(auto & cell : tria.active_cell_iterators())
          {
            if(not cell->is_locally_owned() or cell->level() >= opt.max_level)
              continue;
            bool const match =
              (opt.scenario == FSIScenario::AnalyticalPiston) ?
                (cell->center()[0] > 0.65 and cell->center()[1] > -0.25) :
                (cell->center().distance(dealii::Point<dim>(0.15, -0.05)) <
                 (step == 0 ? 0.18 : 0.11));
            if(match)
            {
              cell->set_refine_flag();
              flagged = true;
            }
          }
          if(dealii::Utilities::MPI::logical_or(flagged, this->mpi_comm))
            tria.execute_coarsening_and_refinement();
        }
      }
    };

    GridUtilities::create_triangulation_with_multigrid<dim>(grid,
                                                            this->mpi_comm,
                                                            this->param.grid,
                                                            true /* involves_h_multigrid */,
                                                            lambda_create_tria,
                                                            {});

    if(opt.curved_wavy_interface)
    {
      std::shared_ptr<dealii::Mapping<dim>> lin_map;
      GridUtilities::create_mapping(lin_map, opt.element_type, 1);

      WavyInterfaceDeformation<dim> wavy_fn(0.10);
      auto map_dof = std::make_shared<MappingDoFVector<dim, Number>>(opt.mapping_degree);
      map_dof->initialize_mapping_from_function(*lin_map, *grid.triangulation, wavy_fn);

      mapping            = std::const_pointer_cast<dealii::Mapping<dim>>(map_dof->get_mapping());
      multigrid_mappings = std::make_shared<MultigridMappings<dim, Number>>(
        map_dof, this->param.mapping_degree_coarse_grids);
    }
    else
    {
      GridUtilities::create_mapping_with_multigrid(mapping,
                                                   multigrid_mappings,
                                                   this->param.grid.element_type,
                                                   this->param.mapping_degree,
                                                   this->param.mapping_degree_coarse_grids,
                                                   true /* involves_h_multigrid */);
    }
  }

  void
  set_boundary_descriptor() override
  {
    auto & bd = this->boundary_descriptor;
    bd->dirichlet_bc.insert(
      std::make_pair(BID_OUTER, std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim)));
    bd->dirichlet_bc_initial_acceleration.insert(
      std::make_pair(BID_OUTER, std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim)));
    bd->dirichlet_bc_component_mask.insert(std::make_pair(BID_OUTER, dealii::ComponentMask()));

    bd->dirichlet_bc.insert(
      std::make_pair(BID_LATERAL, std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim)));
    bd->dirichlet_bc_initial_acceleration.insert(
      std::make_pair(BID_LATERAL, std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim)));
    bd->dirichlet_bc_component_mask.insert(
      std::make_pair(BID_LATERAL, dealii::ComponentMask(std::vector<bool>{true, false})));

    bd->neumann_cached_bc.insert(BID_FSI);
  }

  void
  set_material_descriptor() override
  {
    this->material_descriptor->insert(std::make_pair(
      0,
      std::make_shared<Structure::StVenantKirchhoffData<dim>>(
        Structure::MaterialType::StVenantKirchhoff,
        piston.youngs_modulus,
        piston.poissons_ratio,
        Structure::Type2D::PlaneStrain)));
  }

  void
  set_field_functions() override
  {
    auto & ff = this->field_functions;
    if(opt.scenario == FSIScenario::AnalyticalPiston)
    {
      ff->right_hand_side      = std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim);
      ff->initial_displacement = std::make_shared<PistonStructDisp<dim>>(piston);
      ff->initial_velocity     = std::make_shared<PistonStructVel<dim>>(piston);
    }
    else if(opt.scenario == FSIScenario::CurvedWavySimplexPulse)
    {
      ff->initial_displacement = std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim);
      ff->initial_velocity     = std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim);
      ff->right_hand_side =
        std::make_shared<TranslatingPulseForce<dim>>(0.60, 4.0, -0.06, 180.0, 0.065);
    }
    else
    {
      ff->initial_displacement = std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim);
      ff->initial_velocity     = std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim);
      ff->right_hand_side =
        std::make_shared<TranslatingPulseForce<dim>>(0.50, 0.0, -0.30, 100.0, 0.09);
    }
  }

  std::shared_ptr<Structure::PostProcessor<dim, Number>>
  create_postprocessor() override
  {
    Structure::PostProcessorData<dim> pp_data;
    return std::make_shared<Structure::PostProcessor<dim, Number>>(pp_data, this->mpi_comm);
  }

  AMRFSIOptions    opt;
  PistonAnalytical piston;
};

template<int dim, typename Number>
class TestFSIApp : public FSI::ApplicationBase<dim, Number>
{
public:
  TestFSIApp(AMRFSIOptions const &    opt,
             PistonAnalytical const & piston,
             MPI_Comm const &         comm)
  {
    this->fluid     = std::make_shared<TestFluidFSIApp<dim, Number>>(opt, piston, comm);
    this->structure = std::make_shared<TestStructureFSIApp<dim, Number>>(opt, piston, comm);
  }
};

std::string
write_fsi_parameter_json(AMRFSIOptions const & opt,
                         std::string const &   dir,
                         MPI_Comm const &      comm)
{
  std::string const json_path = dir + "/fsi_amr_input.json";
  if(dealii::Utilities::MPI::this_mpi_process(comm) == 0)
  {
    std::string const scheme_str =
      (opt.coupling_scheme == FSI::CouplingScheme::Partitioned) ? "Partitioned" : "Monolithic";
    std::string const update_str =
      (opt.update_method == FSI::UpdateMethod::ImplicitPressureStructure) ?
        "ImplicitPressureStructure" :
        "Implicit";
    std::string const traction_str =
      (opt.traction_transfer == FSI::TractionTransfer::Residual) ? "Residual" : "PointEvaluation";

    std::ofstream out(json_path);
    out << "{\n"
        << "  \"FSI\": {\n"
        << "    \"CouplingScheme\": \"" << scheme_str << "\",\n"
        << "    \"AccelerationMethod\": \"IQN_ILS\",\n"
        << "    \"UpdateMethod\": \"" << update_str << "\",\n"
        << "    \"CouplingMethod\": \"DirichletRobinAdaptiveParameter\",\n"
        << "    \"RobinParameterScale\": \"0.05\",\n"
        << "    \"OmegaInit\": \"0.5\",\n"
        << "    \"ReusedTimeSteps\": \"" << ((opt.write_restart or opt.read_restart) ? "0" : "2")
        << "\",\n"
        << "    \"PartitionedMaxIter\": \"50\",\n"
        << "    \"AbsTol\": \"1.0e-10\",\n"
        << "    \"RelTol\": \"1.0e-8\",\n"
        << "    \"TractionTransfer\": \"" << traction_str << "\",\n"
        << "    \"GeometricTolerance\": \"" << opt.geometric_tolerance << "\",\n"
        << "    \"SchurPreconditionerType\": \"AddedMassDtN\",\n"
        << "    \"AddedMassVariant\": \"MultigridVcycle\"\n"
        << "  }\n"
        << "}\n";
  }
  MPI_Barrier(comm);
  return json_path;
}

// A non-uniform vector field on the structure, such that interface points
// bound to wrong cells give wrong values.
class InterfaceCheckField : public dealii::Function<2>
{
public:
  InterfaceCheckField() : dealii::Function<2>(2)
  {
  }

  double
  value(dealii::Point<2> const & p, unsigned int const component) const override
  {
    return component == 0 ? std::sin(3.0 * p[0]) + p[1] * p[1] : p[0] * p[1] - 2.0 * p[1];
  }
};

// Compares the interface coupling after AMR, rebound by CellId without a
// point search, with a fresh one: the values of a structure field in the
// interface points of the fluid and of the ALE problem found by a new point
// search, and the interface points with those of new containers. Changes the
// state of the driver, so it is called at the end of a run.
void
compare_rebound_with_fresh_coupling(FSI::Driver<2, double> const & driver,
                                    TestFSIApp<2, double> const &  app,
                                    AMRFSIOptions const &          opt,
                                    AMRFSIDiagnostics &            diag,
                                    MPI_Comm const &               comm)
{
  using VectorType = dealii::LinearAlgebra::distributed::Vector<double>;
  using Container  = ContainerInterfaceData<1, 2, double>;

  auto const & fl = *driver.get_fluid();
  auto const & st = *driver.get_structure();

  VectorType field;
  st.pde_operator->initialize_dof_vector(field);
  dealii::VectorTools::interpolate(*st.mapping,
                                   st.pde_operator->get_dof_handler(),
                                   InterfaceCheckField(),
                                   field);

  double                          value_diff = 0.0, point_diff = 0.0;
  dealii::types::global_dof_index n_points = 0;

  auto const compare_values = [&](InterfaceCoupling<1, 2, double> &  rebound,
                                  std::shared_ptr<Container> const & container) {
    rebound.update_data(field);
    std::map<unsigned int, std::vector<dealii::Tensor<1, 2>>> rebound_values;
    for(auto const q : container->get_quad_indices())
      rebound_values[q] = container->get_array_solution(q);

    InterfaceCoupling<1, 2, double> fresh;
    fresh.setup(container,
                st.pde_operator->get_dof_handler(),
                *st.mapping,
                std::vector<bool>(),
                opt.geometric_tolerance);
    fresh.update_data(field);
    for(auto const q : container->get_quad_indices())
    {
      auto const & values = container->get_array_solution(q);
      AssertThrow(values.size() == rebound_values[q].size(),
                  dealii::ExcMessage("Different numbers of interface points."));
      n_points += values.size();
      for(unsigned int i = 0; i < values.size(); ++i)
        value_diff = std::max(value_diff, (values[i] - rebound_values[q][i]).norm());
    }
  };

  auto const compare_points = [&](std::vector<dealii::Point<2>> const & a,
                                  std::vector<dealii::Point<2>> const & b) {
    AssertThrow(a.size() == b.size(), dealii::ExcMessage("Different numbers of interface points."));
    for(unsigned int i = 0; i < a.size(); ++i)
      point_diff = std::max(point_diff, a[i].distance(b[i]));
  };

  // structure to ALE: Poisson mesh motion on the undeformed fluid mesh
  {
    auto const poisson_ale =
      std::dynamic_pointer_cast<Poisson::DeformedMapping<2, double>>(fl.ale_mapping);
    AssertThrow(poisson_ale, dealii::ExcMessage("Expected Poisson mesh motion."));
    auto const & op        = *poisson_ale->get_pde_operator();
    auto const   container = op.get_container_interface_data();

    compare_values(*driver.get_structure_to_ale(), container);

    Container fresh;
    fresh.setup(*op.get_matrix_free(),
                op.get_dof_index(),
                container->get_quad_indices(),
                app.fluid->get_boundary_descriptor_ale_poisson()->dirichlet_cached_bc);
    for(auto const q : container->get_quad_indices())
      compare_points(fresh.get_array_q_points(q), container->get_array_q_points(q));
  }

  // structure to fluid: points of the fluid interface on the undeformed mesh
  {
    auto const container = fl.pde_operator->get_container_interface_data();

    compare_values(*driver.get_structure_to_fluid(), container);

    std::map<unsigned int, std::vector<dealii::Point<2>>> rebound_points;
    for(auto const q : container->get_quad_indices())
      rebound_points[q] = container->get_array_q_points(q);
    fl.ale_mapping->pull_back_to_undeformed(*fl.grid->triangulation);
    fl.pde_operator->update_after_grid_motion(true);
    fl.pde_operator->refresh_container_interface_data();
    for(auto const q : container->get_quad_indices())
      compare_points(container->get_array_q_points(q), rebound_points[q]);
  }

  diag.rebind_value_diff = dealii::Utilities::MPI::max(value_diff, comm);
  diag.rebind_point_diff = dealii::Utilities::MPI::max(point_diff, comm);
  diag.rebind_n_points   = dealii::Utilities::MPI::sum(n_points, comm);
}

AMRFSIDiagnostics
run_fsi_case(AMRFSIOptions const & opt, std::string const & work_dir, MPI_Comm const & comm)
{
  AMRFSIDiagnostics diag;
  PistonAnalytical  piston;
  std::string const json_path = write_fsi_parameter_json(opt, work_dir, comm);

  ScopedSilenceCout silence;

  auto app    = std::make_shared<TestFSIApp<2, double>>(opt, piston, comm);
  auto driver = std::make_shared<FSI::Driver<2, double>>(json_path, comm, app, true);
  driver->setup();

  diag.fluid_cells.push_back(
    driver->get_fluid()->grid->triangulation->n_global_active_cells());
  diag.structure_cells.push_back(
    driver->get_structure()->grid->triangulation->n_global_active_cells());

  driver->solve();

  auto const & fl = *driver->get_fluid();
  auto const & st = *driver->get_structure();

  diag.fluid_cells.push_back(fl.grid->triangulation->n_global_active_cells());
  diag.structure_cells.push_back(st.grid->triangulation->n_global_active_cells());
  diag.searches_s2f   = driver->get_structure_to_fluid()->get_n_point_searches();
  diag.searches_s2ale = driver->get_structure_to_ale()->get_n_point_searches();

  double const t_end  = fl.time_integrator->get_time();
  auto const & u_end  = fl.time_integrator->get_velocity();
  auto const & p_end  = fl.time_integrator->get_pressure();
  auto const & d_end  = st.time_integrator->get_displacement_n();
  diag.final_u_l2     = u_end.l2_norm();
  diag.final_d_l2     = d_end.l2_norm();
  diag.max_disp_inf   = d_end.linfty_norm();

  int wake_lv  = 0;
  int front_lv = 0;
  for(auto const & cell : fl.grid->triangulation->active_cell_iterators())
  {
    if(not cell->is_locally_owned())
      continue;
    if(cell->center().distance(dealii::Point<2>(0.15, 0.05)) < 0.10)
      wake_lv = std::max(wake_lv, cell->level());
    if(cell->center().distance(dealii::Point<2>(0.72, 0.06)) < 0.14)
      front_lv = std::max(front_lv, cell->level());
  }
  diag.fluid_wake_level  = dealii::Utilities::MPI::max(wake_lv, comm);
  diag.fluid_front_level = dealii::Utilities::MPI::max(front_lv, comm);

  if(opt.scenario == FSIScenario::InteriorOnlyRebind)
    compare_rebound_with_fresh_coupling(*driver, *app, opt, diag, comm);

  if(opt.scenario == FSIScenario::AnalyticalPiston)
  {
    PistonFluidVel<2>   exact_u(piston);
    PistonFluidPres<2>  exact_p(piston);
    PistonStructDisp<2> exact_d(piston);
    exact_u.set_time(t_end);
    exact_p.set_time(t_end);
    exact_d.set_time(t_end);

    auto const & dh_u  = fl.pde_operator->get_dof_handler_u();
    auto const & dh_p  = fl.pde_operator->get_dof_handler_p();
    auto const & dh_s  = st.pde_operator->get_dof_handler();
    auto const & map_f = *fl.pde_operator->get_mapping();
    auto const & map_s = *st.mapping_reference;

    dealii::LinearAlgebra::distributed::Vector<double> u_g(
      dh_u.locally_owned_dofs(), dealii::DoFTools::extract_locally_relevant_dofs(dh_u), comm);
    u_g.copy_locally_owned_data_from(u_end);
    fl.pde_operator->get_constraint_u().distribute(u_g);
    u_g.update_ghost_values();

    dealii::LinearAlgebra::distributed::Vector<double> p_g(
      dh_p.locally_owned_dofs(), dealii::DoFTools::extract_locally_relevant_dofs(dh_p), comm);
    p_g.copy_locally_owned_data_from(p_end);
    p_g.update_ghost_values();

    dealii::LinearAlgebra::distributed::Vector<double> d_g(
      dh_s.locally_owned_dofs(), dealii::DoFTools::extract_locally_relevant_dofs(dh_s), comm);
    d_g.copy_locally_owned_data_from(d_end);
    st.pde_operator->get_affine_constraints_periodicity_and_hanging_nodes().distribute(d_g);
    d_g.update_ghost_values();

    auto const quad_f = create_quadrature<2>(opt.element_type, opt.degree + 2);
    auto const quad_s = create_quadrature<2>(opt.element_type, opt.degree + 2);

    dealii::Vector<float> diff_u(dh_u.get_triangulation().n_active_cells());
    dealii::VectorTools::integrate_difference(
      map_f, dh_u, u_g, exact_u, diff_u, (*quad_f)[0], dealii::VectorTools::L2_norm);
    double sq_u = 0.0;
    for(auto const & cell : dh_u.get_triangulation().active_cell_iterators())
      if(cell->is_locally_owned())
        sq_u += double(diff_u[cell->active_cell_index()]) *
                double(diff_u[cell->active_cell_index()]);
    diag.err_u = std::sqrt(dealii::Utilities::MPI::sum(sq_u, comm));

    dealii::Vector<float> diff_p(dh_p.get_triangulation().n_active_cells());
    dealii::VectorTools::integrate_difference(
      map_f, dh_p, p_g, exact_p, diff_p, (*quad_f)[0], dealii::VectorTools::L2_norm);
    double sq_p = 0.0;
    for(auto const & cell : dh_p.get_triangulation().active_cell_iterators())
      if(cell->is_locally_owned())
        sq_p += double(diff_p[cell->active_cell_index()]) *
                double(diff_p[cell->active_cell_index()]);
    diag.err_p = std::sqrt(dealii::Utilities::MPI::sum(sq_p, comm));

    dealii::Vector<float> diff_d(dh_s.get_triangulation().n_active_cells());
    dealii::VectorTools::integrate_difference(
      map_s, dh_s, d_g, exact_d, diff_d, (*quad_s)[0], dealii::VectorTools::L2_norm);
    double sq_d = 0.0;
    for(auto const & cell : dh_s.get_triangulation().active_cell_iterators())
      if(cell->is_locally_owned())
        sq_d += double(diff_d[cell->active_cell_index()]) *
                double(diff_d[cell->active_cell_index()]);
    diag.err_d = std::sqrt(dealii::Utilities::MPI::sum(sq_d, comm));
  }

  return diag;
}

void
test_analytical_piston_partitioned_and_monolithic(std::string const &                work_dir,
                                                  MPI_Comm const &                   comm,
                                                  dealii::ConditionalOStream const & pcout)
{
  struct SchemeCase
  {
    FSI::CouplingScheme           scheme;
    FSI::UpdateMethod             update;
    IncNS::TemporalDiscretization fl_temp;
  };

  std::vector<SchemeCase> const cases = {
    {FSI::CouplingScheme::Partitioned,
     FSI::UpdateMethod::Implicit,
     IncNS::TemporalDiscretization::BDFCoupledSolution},
    {FSI::CouplingScheme::Monolithic,
     FSI::UpdateMethod::ImplicitPressureStructure,
     IncNS::TemporalDiscretization::BDFDualSplitting},
    {FSI::CouplingScheme::Monolithic,
     FSI::UpdateMethod::Implicit,
     IncNS::TemporalDiscretization::BDFPressureCorrection}};

  for(auto const & sc : cases)
  {
    AMRFSIOptions opt;
    opt.scenario             = FSIScenario::AnalyticalPiston;
    opt.coupling_scheme      = sc.scheme;
    opt.update_method        = sc.update;
    opt.fluid_temporal       = sc.fl_temp;
    opt.traction_transfer    = FSI::TractionTransfer::Residual;
    opt.element_type         = ElementType::Hypercube;
    opt.triangulation_type   = TriangulationType::Distributed;
    opt.pre_refine_fluid     = true;
    opt.pre_refine_structure = true;
    opt.min_level            = 1;
    opt.max_level            = 3;
    opt.frac_refine          = 0.25;
    opt.frac_coarsen         = 0.30;
    opt.dt                   = 0.01;
    opt.end_time             = 0.04;
    opt.amr_interval         = 2;

    auto const d = run_fsi_case(opt, work_dir, comm);
    AssertThrow(d.searches_s2f > 1 and d.searches_s2ale > 1,
                dealii::ExcMessage("Expected pulled-back interface re-matching during Piston AMR."));
    AssertThrow(std::isfinite(d.err_u) and d.err_u < 2.0e-3 and std::isfinite(d.err_p) and
                  d.err_p < 1.5e-1 and std::isfinite(d.err_d) and d.err_d < 5.0e-4,
                dealii::ExcMessage("Analytical Piston FSI accuracy check failed under AMR."));
  }

  pcout << "Analytical 2D Piston FSI AMR (Partitioned, Monolithic Mode 1 & Mode 2): OK"
        << std::endl;
}

void
test_curved_wavy_simplex_interface_coarsening_and_restart(
  std::string const &                work_dir,
  MPI_Comm const &                   comm,
  dealii::ConditionalOStream const & pcout)
{
  AMRFSIOptions base_opt;
  base_opt.scenario              = FSIScenario::CurvedWavySimplexPulse;
  base_opt.coupling_scheme       = FSI::CouplingScheme::Partitioned;
  base_opt.update_method         = FSI::UpdateMethod::Implicit;
  base_opt.traction_transfer     = FSI::TractionTransfer::PointEvaluation;
  base_opt.fluid_temporal        = IncNS::TemporalDiscretization::BDFCoupledSolution;
  base_opt.mesh_movement         = IncNS::MeshMovementType::Elasticity;
  base_opt.element_type          = ElementType::Simplex;
  base_opt.triangulation_type    = TriangulationType::FullyDistributed;
  base_opt.degree                = 2;
  base_opt.mapping_degree        = 2;
  base_opt.curved_wavy_interface = true;
  base_opt.pre_refine_fluid      = true;
  base_opt.pre_refine_structure  = true;
  base_opt.min_level             = 0;
  base_opt.max_level             = 2;
  base_opt.frac_refine           = 0.25;
  base_opt.frac_coarsen          = 0.60;
  base_opt.dt                    = 0.01;
  base_opt.end_time              = 0.05;
  base_opt.amr_interval          = 2;
  // Tight geometric tolerance << interface deformation (~1e-3), proving that
  // interface point matching executes on the pulled-back higher-order mapped
  // reference grid rather than the deformed ALE configuration.
  base_opt.geometric_tolerance = 1.0e-7;
  base_opt.restart_dir         = work_dir + "/";

  AMRFSIOptions full_opt = base_opt;
  full_opt.write_restart = true;
  auto const full_d      = run_fsi_case(full_opt, work_dir, comm);

  AssertThrow(full_d.max_disp_inf > 2.0e-4,
              dealii::ExcMessage("Expected curved simplex FSI displacement >> geometric_tolerance."));
  AssertThrow(full_d.searches_s2f > 1,
              dealii::ExcMessage("Expected pulled-back point search on curved wavy simplex FSI."));
  AssertThrow(full_d.fluid_front_level > full_d.fluid_wake_level,
              dealii::ExcMessage(
                "Expected local coarsening in wake and local refinement at front on curved "
                "simplex FSI interface (front=" +
                std::to_string(full_d.fluid_front_level) +
                ", wake=" + std::to_string(full_d.fluid_wake_level) + ")."));

  AMRFSIOptions rest_opt = base_opt;
  rest_opt.read_restart  = true;
  auto const rest_d      = run_fsi_case(rest_opt, work_dir, comm);

  AssertThrow(full_d.fluid_cells.back() == rest_d.fluid_cells.back() and
                full_d.structure_cells.back() == rest_d.structure_cells.back(),
              dealii::ExcMessage("Restarted FSI AMR active cell counts did not match."));
  AssertThrow(std::abs(full_d.final_u_l2 - rest_d.final_u_l2) < 1.0e-7 and
                std::abs(full_d.final_d_l2 - rest_d.final_d_l2) < 1.0e-8,
              dealii::ExcMessage("Restarted FSI AMR solution norms did not match full run (u: " +
                                 std::to_string(full_d.final_u_l2) + " vs " +
                                 std::to_string(rest_d.final_u_l2) +
                                 ", d: " + std::to_string(full_d.final_d_l2) + " vs " +
                                 std::to_string(rest_d.final_d_l2) + ")."));

  pcout << "Curved MappingDoFVector(2) wavy simplex FSI AMR (pulled-back match & restart): OK"
        << std::endl;
}

void
test_interior_only_amr_skips_point_search(std::string const &                work_dir,
                                          MPI_Comm const &                   comm,
                                          dealii::ConditionalOStream const & pcout)
{
  AMRFSIOptions opt;
  opt.scenario                = FSIScenario::InteriorOnlyRebind;
  opt.coupling_scheme         = FSI::CouplingScheme::Partitioned;
  opt.update_method           = FSI::UpdateMethod::Implicit;
  opt.traction_transfer       = FSI::TractionTransfer::Residual;
  opt.fluid_temporal          = IncNS::TemporalDiscretization::BDFCoupledSolution;
  opt.mesh_movement           = IncNS::MeshMovementType::Poisson;
  opt.element_type            = ElementType::Hypercube;
  opt.triangulation_type      = TriangulationType::Distributed;
  opt.preserve_boundary_cells = true;
  opt.min_level               = 1;
  opt.max_level               = 3;
  opt.frac_refine             = 0.30;
  opt.frac_coarsen            = 0.0;
  opt.dt                      = 0.01;
  opt.end_time                = 0.03;
  opt.amr_interval            = 2;

  auto const d = run_fsi_case(opt, work_dir, comm);
  AssertThrow(d.fluid_cells.back() > d.fluid_cells.front() and
                d.structure_cells.back() > d.structure_cells.front(),
              dealii::ExcMessage("Expected interior cells to refine when preserve_boundary_cells."));
  AssertThrow(d.searches_s2f == 1 and d.searches_s2ale == 1,
              dealii::ExcMessage(
                "Expected zero extra geometric point searches when no FSI interface face changed."));
  AssertThrow(d.rebind_n_points > 0, dealii::ExcMessage("No interface points compared."));
  AssertThrow(d.rebind_point_diff < 1.e-12 and d.rebind_value_diff < 1.e-12,
              dealii::ExcMessage("Rebound interface coupling differs from a fresh one: points " +
                                 std::to_string(d.rebind_point_diff) + ", values " +
                                 std::to_string(d.rebind_value_diff) + "."));


  pcout << "Interior-only FSI AMR non-searching CellId interface rebind: OK" << std::endl;
}
} // namespace

int
main(int argc, char ** argv)
{
  try
  {
    dealii::Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);
    MPI_Comm const                           comm = MPI_COMM_WORLD;
    dealii::ConditionalOStream const         pcout(
      std::cout, dealii::Utilities::MPI::this_mpi_process(comm) == 0);

    std::string const work_dir =
      (std::filesystem::current_path() / "exadg_amr_fsi_test").string();
    if(dealii::Utilities::MPI::this_mpi_process(comm) == 0)
    {
      std::filesystem::remove_all(work_dir);
      std::filesystem::create_directories(work_dir);
    }
    MPI_Barrier(comm);

    test_analytical_piston_partitioned_and_monolithic(work_dir, comm, pcout);
    test_curved_wavy_simplex_interface_coarsening_and_restart(work_dir, comm, pcout);
    test_interior_only_amr_skips_point_search(work_dir, comm, pcout);

    MPI_Barrier(comm);
    if(dealii::Utilities::MPI::this_mpi_process(comm) == 0)
      std::filesystem::remove_all(work_dir);
  }
  catch(std::exception & exc)
  {
    std::cerr << std::endl
              << "----------------------------------------------------" << std::endl
              << "Exception on processing: " << std::endl
              << exc.what() << std::endl
              << "Aborting!" << std::endl
              << "----------------------------------------------------" << std::endl;
    return 1;
  }
  catch(...)
  {
    std::cerr << std::endl
              << "----------------------------------------------------" << std::endl
              << "Unknown exception!" << std::endl
              << "Aborting!" << std::endl
              << "----------------------------------------------------" << std::endl;
    return 1;
  }

  return 0;
}
