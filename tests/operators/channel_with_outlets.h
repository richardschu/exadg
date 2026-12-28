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

#ifndef EXADG_TESTS_OPERATORS_CHANNEL_WITH_OUTLETS_H_
#define EXADG_TESTS_OPERATORS_CHANNEL_WITH_OUTLETS_H_

// C/C++
#include <cmath>
#include <functional>
#include <iostream>
#include <sstream>
#include <vector>

// deal.II
#include <deal.II/base/conditional_ostream.h>
#include <deal.II/base/function.h>
#include <deal.II/base/mpi.h>
#include <deal.II/fe/mapping_q.h>
#include <deal.II/grid/grid_generator.h>

// ExaDG
#include <exadg/grid/grid.h>
#include <exadg/grid/grid_utilities.h>
#include <exadg/incompressible_navier_stokes/postprocessor/postprocessor.h>
#include <exadg/incompressible_navier_stokes/spatial_discretization/create_operator.h>
#include <exadg/incompressible_navier_stokes/time_integration/create_time_integrator.h>
#include <exadg/incompressible_navier_stokes/user_interface/boundary_descriptor.h>
#include <exadg/incompressible_navier_stokes/user_interface/field_functions.h>
#include <exadg/incompressible_navier_stokes/user_interface/parameters.h>

namespace ExaDG
{
struct ScopedCoutSilence
{
  ScopedCoutSilence() : old_buf(std::cout.rdbuf(sink.rdbuf()))
  {
  }

  ~ScopedCoutSilence()
  {
    std::cout.rdbuf(old_buf);
  }

  std::ostringstream sink;
  std::streambuf *   old_buf;
};

inline double
inflow_rate(double const t)
{
  return 1.0 + 0.25 * std::sin(2.0 * dealii::numbers::PI * t);
}

template<int dim>
class ParabolicChannelVelocity : public dealii::Function<dim>
{
public:
  explicit ParabolicChannelVelocity(double const height_in)
    : dealii::Function<dim>(dim, 0.0), H(height_in)
  {
  }

  double
  value(dealii::Point<dim> const & p, unsigned int const component = 0) const override
  {
    if(component != 0)
      return 0.0;

    double const q   = inflow_rate(this->get_time());
    double const eta = 2.0 * p[1] / H;
    return 1.5 * (q / H) * (1.0 - eta * eta);
  }

private:
  double const H;
};

/*
 * Unsteady flow through a 2D channel with a prescribed velocity at the inlet
 * (boundary ID 1) and one outlet (2) or two outlets (2: upper half, 3: lower half).
 * set_outlets() prescribes the pressure at the outlets, after_solve() is called at
 * the end of each time step before the time integrator updates the models at the
 * outlets. A restarted simulation continues at the time stored in the restart files.
 * set_parameters() can change the parameters, velocity_end is the velocity at the end.
 */
inline void
run_channel(MPI_Comm const                                              mpi_comm,
            IncNS::TemporalDiscretization const                         temporal_discretization,
            double const                                                density,
            unsigned int const                                          n_outlets,
            std::function<void(IncNS::BoundaryDescriptor<2> &)> const & set_outlets,
            std::function<void()> const &                               after_solve,
            double const                                                dt,
            unsigned int const                                          n_steps,
            unsigned int const                                          bdf_order = 2,
            IncNS::FormulationPressureGradientTerm const                grad_form =
              IncNS::FormulationPressureGradientTerm::Weak,
            RestartData const * const restart_data                                    = nullptr,
            bool const                restarted_simulation                            = false,
            bool const                extrapolate_flow_rate_change_of_viscous_step    = false,
            bool const                correct_divergence_error                        = true,
            Device const              device                                          = Device::CPU,
            unsigned int const        n_refinements                                   = 0,
            std::function<void(IncNS::Parameters &)> const &           set_parameters = nullptr,
            dealii::LinearAlgebra::distributed::Vector<double> * const velocity_end   = nullptr)
{
  using Number       = double;
  int constexpr dim  = 2;
  double constexpr L = 2.0;
  double constexpr H = 1.0;

  ScopedCoutSilence silence;

  IncNS::Parameters param;
  param.problem_type                   = IncNS::ProblemType::Unsteady;
  param.equation_type                  = IncNS::EquationType::NavierStokes;
  param.solver_type                    = IncNS::SolverType::Unsteady;
  param.temporal_discretization        = temporal_discretization;
  param.treatment_of_convective_term   = IncNS::TreatmentOfConvectiveTerm::Explicit;
  param.formulation_viscous_term       = IncNS::FormulationViscousTerm::LaplaceFormulation;
  param.IP_formulation_viscous         = IncNS::InteriorPenaltyFormulation::SIPG;
  param.formulation_convective_term    = IncNS::FormulationConvectiveTerm::DivergenceFormulation;
  param.upwind_factor                  = 0.5;
  param.gradp_formulation              = grad_form;
  param.use_outflow_bc_convective_term = true;
  param.right_hand_side                = false;

  param.order_extrapolation_pressure_nbc             = bdf_order;
  param.order_extrapolation_pressure_rhs             = bdf_order;
  param.order_pressure_extrapolation                 = 1;
  param.extrapolate_flow_rate_change_of_viscous_step = extrapolate_flow_rate_change_of_viscous_step;
  param.divergence_error_correction                  = correct_divergence_error ?
                                                         IncNS::DivergenceErrorCorrection::On :
                                                         IncNS::DivergenceErrorCorrection::Off;

  param.start_time                    = 0.0;
  param.end_time                      = n_steps * dt;
  param.calculation_of_time_step_size = IncNS::TimeStepCalculation::UserSpecified;
  param.adaptive_time_stepping        = false;
  param.time_step_size                = dt;
  param.order_time_integrator         = bdf_order;
  param.start_with_low_order          = not restarted_simulation;
  param.density                       = density;
  param.viscosity                     = 0.1;

  param.grid.n_refine_global        = n_refinements;
  param.grid.triangulation_type     = TriangulationType::Distributed;
  param.grid.element_type           = ElementType::Hypercube;
  param.mapping_degree              = 1;
  param.mapping_degree_coarse_grids = 1;
  param.degree_u                    = 2;
  param.degree_p                    = IncNS::DegreePressure::MixedOrder;

  // Tight linear tolerances for clean verification across all 4 solvers
  param.solver_data_coupled           = SolverData(500, 1.e-13, 1.e-11, LinearSolver::FGMRES, 100);
  param.preconditioner_coupled        = IncNS::PreconditionerCoupled::BlockTriangular;
  param.preconditioner_velocity_block = IncNS::MomentumPreconditioner::PointJacobi;
  param.preconditioner_pressure_block =
    IncNS::SchurComplementPreconditioner::PressureConvectionDiffusion;
  param.multigrid_data_pressure_block.type = MultigridType::cphMG;

  param.solver_data_momentum =
    (temporal_discretization == IncNS::TemporalDiscretization::BDFDualSplitting or
     temporal_discretization == IncNS::TemporalDiscretization::BDFConsistentSplitting) ?
      SolverData(500, 1.e-13, 1.e-11, LinearSolver::CG) :
      SolverData(500, 1.e-13, 1.e-11, LinearSolver::GMRES, 100);
  param.preconditioner_momentum =
    (temporal_discretization == IncNS::TemporalDiscretization::BDFDualSplitting) ?
      IncNS::MomentumPreconditioner::InverseMassMatrix :
      IncNS::MomentumPreconditioner::PointJacobi;

  param.solver_data_pressure_poisson    = SolverData(500, 1.e-13, 1.e-11, LinearSolver::CG, 100);
  param.preconditioner_pressure_poisson = IncNS::PreconditionerPressurePoisson::Multigrid;
  param.multigrid_data_pressure_poisson.type = MultigridType::cphMG;

  param.solver_data_projection    = SolverData(500, 1.e-13, 1.e-11, LinearSolver::CG);
  param.preconditioner_projection = IncNS::PreconditionerProjection::InverseMassMatrix;
  param.use_divergence_penalty    = false;
  param.use_continuity_penalty    = false;

  param.device = device;
  if(device == Device::GPU)
  {
    // also test the small levels on the GPU
    param.grid.create_coarse_triangulations                   = true;
    param.multigrid_data_pressure_poisson.min_unknowns_device = 0;
    param.multigrid_data_pressure_block.min_unknowns_device   = 0;
  }

  if(restart_data != nullptr)
    param.restart_data = *restart_data;
  param.restarted_simulation = restarted_simulation;

  if(set_parameters)
    set_parameters(param);

  dealii::ConditionalOStream silent_pcout(silence.sink, false);
  param.check(silent_pcout);

  auto       grid = std::make_shared<Grid<dim>>();
  auto const lambda_create_tria =
    [&](dealii::Triangulation<dim, dim> & tria,
        std::vector<dealii::GridTools::PeriodicFacePair<
          typename dealii::Triangulation<dim>::cell_iterator>> & /* periodic_face_pairs */,
        unsigned int const global_refinements,
        std::vector<unsigned int> const & /* vector_local_refinements */) {
      dealii::GridGenerator::subdivided_hyper_rectangle(tria,
                                                        {4, 2},
                                                        dealii::Point<dim>(0.0, -0.5 * H),
                                                        dealii::Point<dim>(L, 0.5 * H));

      // Boundary IDs: 1 = inlet (x = 0), 2, 3 = outlets (x = L), 0 = walls (y = +-H/2)
      for(auto const & cell : tria.cell_iterators())
      {
        for(unsigned int const f : cell->face_indices())
        {
          if(cell->face(f)->at_boundary())
          {
            double const x = cell->face(f)->center()[0];
            double const y = cell->face(f)->center()[1];
            if(std::abs(x - 0.0) < 1.e-12)
              cell->face(f)->set_boundary_id(1);
            else if(std::abs(x - L) < 1.e-12)
              cell->face(f)->set_boundary_id(n_outlets == 2 and y < 0.0 ? 3 : 2);
            else
              cell->face(f)->set_boundary_id(0);
          }
        }
      }

      tria.refine_global(global_refinements);
    };

  GridUtilities::create_triangulation_with_multigrid<dim>(
    *grid, mpi_comm, param.grid, param.involves_h_multigrid(), lambda_create_tria, {});

  std::shared_ptr<dealii::Mapping<dim>>           mapping;
  std::shared_ptr<MultigridMappings<dim, Number>> multigrid_mappings;
  GridUtilities::create_mapping_with_multigrid(mapping,
                                               multigrid_mappings,
                                               param.grid.element_type,
                                               param.mapping_degree,
                                               param.mapping_degree_coarse_grids,
                                               param.involves_h_multigrid());

  auto boundary_descriptor = std::make_shared<IncNS::BoundaryDescriptor<dim>>();
  boundary_descriptor->velocity->dirichlet_bc[0] =
    std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim);
  boundary_descriptor->pressure->neumann_bc.insert(0);

  boundary_descriptor->velocity->dirichlet_bc[1] =
    std::make_shared<ParabolicChannelVelocity<dim>>(H);
  boundary_descriptor->pressure->neumann_bc.insert(1);

  for(unsigned int i = 0; i < n_outlets; ++i)
    boundary_descriptor->velocity->neumann_bc[2 + i] =
      std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim);
  set_outlets(*boundary_descriptor);

  auto field_functions                       = std::make_shared<IncNS::FieldFunctions<dim>>();
  field_functions->initial_solution_velocity = std::make_shared<ParabolicChannelVelocity<dim>>(H);
  field_functions->initial_solution_pressure =
    std::make_shared<dealii::Functions::ZeroFunction<dim>>(1);
  field_functions->analytical_solution_velocity =
    std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim);
  field_functions->analytical_solution_pressure =
    std::make_shared<dealii::Functions::ZeroFunction<dim>>(1);
  field_functions->right_hand_side = std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim);

  auto pde_operator = IncNS::create_operator<dim, Number>(grid,
                                                          mapping,
                                                          multigrid_mappings,
                                                          boundary_descriptor,
                                                          field_functions,
                                                          param,
                                                          "fluid",
                                                          mpi_comm);
  pde_operator->setup();

  IncNS::PostProcessorData<dim> pp_data;
  auto postprocessor = std::make_shared<IncNS::PostProcessor<dim, Number>>(pp_data, mpi_comm);
  postprocessor->setup(*pde_operator, restarted_simulation);

  std::shared_ptr<HelpersALE<dim, Number>> helpers_ale;
  auto time_integrator = IncNS::create_time_integrator<dim, Number>(
    pde_operator, helpers_ale, postprocessor, param, mpi_comm, true /* is_test */);
  time_integrator->setup(restarted_simulation);

  while(not time_integrator->finished())
  {
    time_integrator->advance_one_timestep_pre_solve(true);
    time_integrator->advance_one_timestep_solve();
    after_solve();
    time_integrator->advance_one_timestep_post_solve();
  }

  if(velocity_end != nullptr)
  {
    velocity_end->reinit(time_integrator->get_velocity());
    velocity_end->copy_locally_owned_data_from(time_integrator->get_velocity());
  }
}
} // namespace ExaDG

#endif /* EXADG_TESTS_OPERATORS_CHANNEL_WITH_OUTLETS_H_ */
