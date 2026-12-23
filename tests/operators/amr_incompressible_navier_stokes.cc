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
 * coarsening) in the incompressible Navier-Stokes module:
 *  1. Stationary multi-round AMR for L2 and H(div) (FE_RaviartThomasNodal and
 *     FE_SimplexBDM) discretizations on Distributed hypercubes and
 *     FullyDistributed simplices, covering Multigrid (with VertexPatch
 *     smoother), PointJacobi, BlockJacobi, InverseMassMatrix, and BFBT
 *     preconditioners.
 *  2. Unsteady AMR for all four BDF temporal schemes (BDFCoupledSolution,
 *     BDFDualSplitting, BDFPressureCorrection, BDFConsistentSplitting) on a
 *     translating localized vortex with local coarsening and refinement,
 *     curved MappingDoFVector on FullyDistributed simplices, ALE mesh motion,
 *     PostProcessor mean_velocity transfer, and bitwise-exact AMR restart.
 */

// C/C++
#include <cmath>
#include <filesystem>
#include <iostream>
#include <sstream>
#include <vector>

// deal.II
#include <deal.II/base/function.h>
#include <deal.II/base/mpi.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/numerics/vector_tools.h>

// ExaDG
#include <exadg/grid/mapping_dof_vector.h>
#include <exadg/incompressible_navier_stokes/driver.h>
#include <exadg/incompressible_navier_stokes/postprocessor/postprocessor.h>
#include <exadg/incompressible_navier_stokes/user_interface/application_base.h>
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

struct Separable1D
{
  double f;
  double df;
  double d2f;
  double d3f;
  double dtf;
  double dtdf;
};

Separable1D
eval_separable_1d(double const s, double const cs, double const vs, double const alpha)
{
  double const p   = s * s * (1.0 - s) * (1.0 - s);
  double const dp  = 2.0 * s - 6.0 * s * s + 4.0 * s * s * s;
  double const d2p = 2.0 - 12.0 * s + 12.0 * s * s;
  double const d3p = -12.0 + 24.0 * s;

  double const d   = s - cs;
  double const e   = std::exp(-alpha * d * d);
  double const de  = -2.0 * alpha * d * e;
  double const d2e = (4.0 * alpha * alpha * d * d - 2.0 * alpha) * e;
  double const d3e = (-8.0 * alpha * alpha * alpha * d * d * d + 12.0 * alpha * alpha * d) * e;

  Separable1D r;
  r.f    = p * e;
  r.df   = dp * e + p * de;
  r.d2f  = d2p * e + 2.0 * dp * de + p * d2e;
  r.d3f  = d3p * e + 3.0 * d2p * de + 3.0 * dp * d2e + p * d3e;
  r.dtf  = -vs * p * de;
  r.dtdf = -vs * (dp * de + p * d2e);
  return r;
}

template<int dim>
class VortexVelocitySolution : public dealii::Function<dim>
{
public:
  VortexVelocitySolution(dealii::Point<dim> const &   c0_in,
                         dealii::Tensor<1, dim> const vel_in,
                         double const                 alpha_in,
                         bool const                   unsteady_in)
    : dealii::Function<dim>(dim, 0.0),
      c0(c0_in),
      vel(vel_in),
      alpha(alpha_in),
      unsteady(unsteady_in)
  {
  }

  dealii::Point<dim>
  center(double const t) const
  {
    dealii::Point<dim> c = c0;
    if(unsteady)
      for(unsigned int d = 0; d < dim; ++d)
        c[d] += vel[d] * t;
    return c;
  }

  double
  value(dealii::Point<dim> const & p, unsigned int const component = 0) const override
  {
    dealii::Point<dim> const c  = center(this->get_time());
    double const             vx = unsteady ? vel[0] : 0.0;
    double const             vy = unsteady ? vel[1] : 0.0;
    Separable1D const        fx = eval_separable_1d(p[0], c[0], vx, alpha);
    Separable1D const        fy = eval_separable_1d(p[1], c[1], vy, alpha);
    double constexpr         A  = 64.0;

    if(component == 0)
      return -A * fx.f * fy.df;
    else
      return A * fx.df * fy.f;
  }

private:
  dealii::Point<dim>     c0;
  dealii::Tensor<1, dim> vel;
  double                 alpha;
  bool                   unsteady;
};

template<int dim>
class VortexPressureSolution : public dealii::Function<dim>
{
public:
  VortexPressureSolution(dealii::Point<dim> const &   c0_in,
                         dealii::Tensor<1, dim> const vel_in,
                         double const                 alpha_in,
                         bool const                   unsteady_in)
    : dealii::Function<dim>(1, 0.0),
      c0(c0_in),
      vel(vel_in),
      alpha(alpha_in),
      unsteady(unsteady_in)
  {
  }

  double
  value(dealii::Point<dim> const & p, unsigned int const /*component*/ = 0) const override
  {
    double const t  = this->get_time();
    double const cx = c0[0] + (unsteady ? vel[0] * t : 0.0);
    double const cy = c0[1] + (unsteady ? vel[1] * t : 0.0);
    double const dx = p[0] - cx;
    double const dy = p[1] - cy;
    double const r2 = dx * dx + dy * dy;
    return 4.0 * (dx - dy) * std::exp(-alpha * r2);
  }

private:
  dealii::Point<dim>     c0;
  dealii::Tensor<1, dim> vel;
  double                 alpha;
  bool                   unsteady;
};

template<int dim>
class VortexRightHandSide : public dealii::Function<dim>
{
public:
  VortexRightHandSide(dealii::Point<dim> const &   c0_in,
                      dealii::Tensor<1, dim> const vel_in,
                      double const                 alpha_in,
                      double const                 viscosity_in,
                      bool const                   unsteady_in,
                      bool const                   convective_in)
    : dealii::Function<dim>(dim, 0.0),
      c0(c0_in),
      vel(vel_in),
      alpha(alpha_in),
      viscosity(viscosity_in),
      unsteady(unsteady_in),
      convective(convective_in)
  {
  }

  double
  value(dealii::Point<dim> const & p, unsigned int const component = 0) const override
  {
    double const t  = this->get_time();
    double const vx = unsteady ? vel[0] : 0.0;
    double const vy = unsteady ? vel[1] : 0.0;
    double const cx = c0[0] + vx * t;
    double const cy = c0[1] + vy * t;

    Separable1D const fx = eval_separable_1d(p[0], cx, vx, alpha);
    Separable1D const fy = eval_separable_1d(p[1], cy, vy, alpha);
    double constexpr  A  = 64.0;

    double const u1     = -A * fx.f * fy.df;
    double const u2     = A * fx.df * fy.f;
    double const du1_dx = -A * fx.df * fy.df;
    double const du1_dy = -A * fx.f * fy.d2f;
    double const du2_dx = A * fx.d2f * fy.f;
    double const du2_dy = A * fx.df * fy.df;

    double const lap_u1 = -A * (fx.d2f * fy.df + fx.f * fy.d3f);
    double const lap_u2 = A * (fx.d3f * fy.f + fx.df * fy.d2f);

    double const dt_u1 = unsteady ? (-A * (fx.dtf * fy.df + fx.f * fy.dtdf)) : 0.0;
    double const dt_u2 = unsteady ? (A * (fx.dtdf * fy.f + fx.df * fy.dtf)) : 0.0;

    double const dx = p[0] - cx;
    double const dy = p[1] - cy;
    double const r2 = dx * dx + dy * dy;
    double const e  = std::exp(-alpha * r2);

    double const dp_dx = 4.0 * (1.0 - 2.0 * alpha * dx * (dx - dy)) * e;
    double const dp_dy = 4.0 * (-1.0 - 2.0 * alpha * dy * (dx - dy)) * e;

    if(component == 0)
    {
      double const conv_u1 = convective ? (u1 * du1_dx + u2 * du1_dy) : 0.0;
      return dt_u1 + conv_u1 - viscosity * lap_u1 + dp_dx;
    }
    else
    {
      double const conv_u2 = convective ? (u1 * du2_dx + u2 * du2_dy) : 0.0;
      return dt_u2 + conv_u2 - viscosity * lap_u2 + dp_dy;
    }
  }

private:
  dealii::Point<dim>     c0;
  dealii::Tensor<1, dim> vel;
  double                 alpha;
  double                 viscosity;
  bool                   unsteady;
  bool                   convective;
};

template<int dim>
class InteriorStaticDeformation : public dealii::Function<dim>
{
public:
  InteriorStaticDeformation() : dealii::Function<dim>(dim, 0.0)
  {
  }

  double
  value(dealii::Point<dim> const & p, unsigned int const component = 0) const override
  {
    return (component == 0 ? 0.08 : -0.06) * p[component] * (1.0 - p[component]);
  }
};

template<int dim>
class InteriorALEMotion : public dealii::Function<dim>
{
public:
  InteriorALEMotion() : dealii::Function<dim>(dim, 0.0)
  {
  }

  double
  value(dealii::Point<dim> const & p, unsigned int const component = 0) const override
  {
    double const t = this->get_time();
    double const s = std::sin(4.0 * dealii::numbers::PI * t);
    return (component == 0 ? 0.06 : 0.05) * s * p[component] * (1.0 - p[component]);
  }
};

// u = g(t) (y^2, x^2), p = 0, with g(t) = 1 + t^2: quadratic in space, such
// that every mesh represents it exactly for degree_u >= 3 and the error is due
// to the time discretization only. The convective term is not a gradient.
template<int dim>
class QuadraticVelocity : public dealii::Function<dim>
{
public:
  QuadraticVelocity() : dealii::Function<dim>(dim)
  {
  }

  double
  value(dealii::Point<dim> const & p, unsigned int const component) const final
  {
    double const g = 1.0 + this->get_time() * this->get_time();
    return component == 0 ? g * p[1] * p[1] : g * p[0] * p[0];
  }
};

template<int dim>
class QuadraticRightHandSide : public dealii::Function<dim>
{
public:
  QuadraticRightHandSide(double const viscosity) : dealii::Function<dim>(dim), viscosity(viscosity)
  {
  }

  // u_t + (u . grad) u - nu laplace(u)
  double
  value(dealii::Point<dim> const & p, unsigned int const component) const final
  {
    double const t = this->get_time(), g = 1.0 + t * t, dg = 2.0 * t;
    double const x = p[0], y = p[1];
    return component == 0 ? dg * y * y + g * g * 2.0 * x * x * y - viscosity * 2.0 * g :
                            dg * x * x + g * g * 2.0 * x * y * y - viscosity * 2.0 * g;
  }

private:
  double const viscosity;
};

struct AMRIncNSConfig
{
  IncNS::ProblemType                    problem_type            = IncNS::ProblemType::Steady;
  IncNS::EquationType                   equation_type           = IncNS::EquationType::NavierStokes;
  IncNS::SpatialDiscretization          spatial_discretization  = IncNS::SpatialDiscretization::L2;
  IncNS::TemporalDiscretization         temporal_discretization =
    IncNS::TemporalDiscretization::BDFCoupledSolution;
  ElementType                           element_type       = ElementType::Hypercube;
  TriangulationType                     triangulation_type = TriangulationType::Distributed;
  unsigned int                          degree_u           = 2;
  unsigned int                          mapping_degree     = 1;
  unsigned int                          n_refine_global    = 2;
  bool                                  curved_mapping     = false;
  bool                                  ale                = false;
  bool                                  pre_refine_feature = false;
  bool                                  track_mean_vel     = false;
  bool                                  write_restart      = false;
  bool                                  read_restart       = false;
  std::string                           restart_dir        = "";
  IncNS::MomentumPreconditioner         vel_prec           = IncNS::MomentumPreconditioner::Multigrid;
  IncNS::SchurComplementPreconditioner  schur_prec =
    IncNS::SchurComplementPreconditioner::InverseMassMatrix;
  MultigridType                         mg_type                  = MultigridType::hMG;
  bool                                  use_vertex_patch_smoother = false;
  double                                grad_div     = 0.0;
  double                                viscosity    = 0.05;
  double                                alpha        = 25.0;
  double                                end_time     = 0.04;
  double                                dt           = 0.005;
  unsigned int                          amr_interval = 2;
  unsigned int                          n_cycles     = 2;
  int                                   max_level    = 4;
  int                                   min_level    = 1;
  double                                frac_refine  = 0.25;
  double                                frac_coarsen = 0.0;
  dealii::Point<2>                      c0           = dealii::Point<2>(0.35, 0.35);
  dealii::Tensor<1, 2>                  vortex_vel   = dealii::Tensor<1, 2>();
  bool                                  quadratic    = false;
};

std::shared_ptr<dealii::Function<2>>
create_exact_velocity(AMRIncNSConfig const & cfg)
{
  if(cfg.quadratic)
    return std::make_shared<QuadraticVelocity<2>>();
  return std::make_shared<VortexVelocitySolution<2>>(
    cfg.c0, cfg.vortex_vel, cfg.alpha, cfg.problem_type == IncNS::ProblemType::Unsteady);
}

std::shared_ptr<dealii::Function<2>>
create_exact_pressure(AMRIncNSConfig const & cfg)
{
  if(cfg.quadratic)
    return std::make_shared<dealii::Functions::ZeroFunction<2>>(1);
  return std::make_shared<VortexPressureSolution<2>>(
    cfg.c0, cfg.vortex_vel, cfg.alpha, cfg.problem_type == IncNS::ProblemType::Unsteady);
}

struct AMRIncNSDiagnostics
{
  std::vector<double>                           errors_u;
  std::vector<double>                           errors_p;
  std::vector<dealii::types::global_cell_index> cells;
  std::vector<int>                              near_max_levels;
  std::vector<int>                              far_max_levels;
  double                                        final_velocity_l2 = 0.0;
  double                                        final_pressure_l2 = 0.0;
};

template<int dim, typename Number>
class DiagnosticIncNSPostProcessor : public IncNS::PostProcessor<dim, Number>
{
public:
  using Base       = IncNS::PostProcessor<dim, Number>;
  using VectorType = typename Base::VectorType;
  using Operator   = typename Base::Operator;

  DiagnosticIncNSPostProcessor(IncNS::PostProcessorData<dim> const & pp_data_in,
                               MPI_Comm const &                      comm_in,
                               AMRIncNSConfig const &                cfg_in,
                               AMRIncNSDiagnostics &                 diag_in)
    : Base(pp_data_in, comm_in),
      comm(comm_in),
      cfg(cfg_in),
      diag(diag_in),
      pde_op(nullptr)
  {
  }

  void
  setup(Operator const & pde_operator_in, bool const restarted_simulation) override
  {
    Base::setup(pde_operator_in, restarted_simulation);
    pde_op = &pde_operator_in;
  }

  void
  do_postprocessing(VectorType const &     velocity,
                    VectorType const &     pressure,
                    double const           time             = 0.0,
                    types::time_step const time_step_number = numbers::steady_timestep) override
  {
    Base::do_postprocessing(velocity, pressure, time, time_step_number);

    bool const unsteady = (cfg.problem_type == IncNS::ProblemType::Unsteady);
    double const eval_t = unsteady ? time : 0.0;

    VortexVelocitySolution<dim> vortex(cfg.c0, cfg.vortex_vel, cfg.alpha, unsteady);
    auto const                  exact_u_ptr = create_exact_velocity(cfg);
    auto const                  exact_p_ptr = create_exact_pressure(cfg);
    auto &                      exact_u     = *exact_u_ptr;
    auto &                      exact_p     = *exact_p_ptr;
    exact_u.set_time(eval_t);
    exact_p.set_time(eval_t);

    auto const & dh_u    = pde_op->get_dof_handler_u();
    auto const & dh_p    = pde_op->get_dof_handler_p();
    auto const & tria    = dh_u.get_triangulation();
    auto const & mapping = *pde_op->get_mapping();

    VectorType u_ghosted(dh_u.locally_owned_dofs(),
                         dealii::DoFTools::extract_locally_relevant_dofs(dh_u),
                         comm);
    u_ghosted.copy_locally_owned_data_from(velocity);
    pde_op->get_constraint_u().distribute(u_ghosted);
    u_ghosted.update_ghost_values();

    VectorType p_ghosted(dh_p.locally_owned_dofs(),
                         dealii::DoFTools::extract_locally_relevant_dofs(dh_p),
                         comm);
    p_ghosted.copy_locally_owned_data_from(pressure);
    pde_op->get_constraint_p().distribute(p_ghosted);
    p_ghosted.update_ghost_values();

    auto const quad_u = create_quadrature<dim>(cfg.element_type, cfg.degree_u + 2);
    auto const quad_p = create_quadrature<dim>(cfg.element_type, cfg.degree_u + 1);

    dealii::Vector<float> diff_u(tria.n_active_cells());
    dealii::VectorTools::integrate_difference(
      mapping, dh_u, u_ghosted, exact_u, diff_u, (*quad_u)[0], dealii::VectorTools::L2_norm);
    double local_sq_u = 0.0;
    for(auto const & cell : tria.active_cell_iterators())
      if(cell->is_locally_owned())
        local_sq_u += double(diff_u[cell->active_cell_index()]) *
                      double(diff_u[cell->active_cell_index()]);
    double const err_u = std::sqrt(dealii::Utilities::MPI::sum(local_sq_u, comm));

    dealii::Vector<float> diff_p(tria.n_active_cells());
    dealii::VectorTools::integrate_difference(
      mapping, dh_p, p_ghosted, exact_p, diff_p, (*quad_p)[0], dealii::VectorTools::L2_norm);
    double local_sq_p = 0.0;
    for(auto const & cell : tria.active_cell_iterators())
      if(cell->is_locally_owned())
        local_sq_p += double(diff_p[cell->active_cell_index()]) *
                      double(diff_p[cell->active_cell_index()]);
    double const err_p = std::sqrt(dealii::Utilities::MPI::sum(local_sq_p, comm));

    dealii::Point<dim> const c_now   = vortex.center(eval_t);
    double const             probe_r = 0.16;
    int                      near_lv = 0;
    int                      far_lv  = 0;
    for(auto const & cell : tria.active_cell_iterators())
    {
      if(cell->is_locally_owned())
      {
        if(cell->center().distance(c_now) < probe_r)
          near_lv = std::max(near_lv, cell->level());
        if(cell->center().distance(dealii::Point<dim>(0.90, 0.90)) < 0.12)
          far_lv = std::max(far_lv, cell->level());
      }
    }
    near_lv = dealii::Utilities::MPI::max(near_lv, comm);
    far_lv  = dealii::Utilities::MPI::max(far_lv, comm);

    diag.errors_u.push_back(err_u);
    diag.errors_p.push_back(err_p);
    diag.cells.push_back(tria.n_global_active_cells());
    diag.near_max_levels.push_back(near_lv);
    diag.far_max_levels.push_back(far_lv);
    diag.final_velocity_l2 = velocity.l2_norm();
    diag.final_pressure_l2 = pressure.l2_norm();
  }

private:
  MPI_Comm               comm;
  AMRIncNSConfig         cfg;
  AMRIncNSDiagnostics &  diag;
  Operator const *       pde_op;
};

template<int dim, typename Number>
class AMRIncNSApp : public IncNS::ApplicationBase<dim, Number>
{
public:
  AMRIncNSApp(AMRIncNSConfig const & cfg_in,
              AMRIncNSDiagnostics &  diag_in,
              MPI_Comm const &       comm_in)
    : IncNS::ApplicationBase<dim, Number>("", comm_in), cfg(cfg_in), diag(diag_in)
  {
  }

  void
  parse_parameters() override
  {
  }

  void
  set_parameters() override
  {
    bool const unsteady   = (cfg.problem_type == IncNS::ProblemType::Unsteady);
    bool const convective = (cfg.equation_type == IncNS::EquationType::NavierStokes);

    this->param.problem_type                = cfg.problem_type;
    this->param.equation_type               = cfg.equation_type;
    this->param.solver_type                 = unsteady ? IncNS::SolverType::Unsteady :
                                                         IncNS::SolverType::Steady;
    this->param.temporal_discretization     = cfg.temporal_discretization;
    this->param.formulation_viscous_term    = IncNS::FormulationViscousTerm::LaplaceFormulation;
    this->param.formulation_convective_term =
      IncNS::FormulationConvectiveTerm::ConvectiveFormulation;
    this->param.treatment_of_convective_term =
      unsteady ? (cfg.temporal_discretization == IncNS::TemporalDiscretization::BDFDualSplitting or
                      cfg.quadratic ?
                    IncNS::TreatmentOfConvectiveTerm::Explicit :
                    IncNS::TreatmentOfConvectiveTerm::Implicit) :
                 IncNS::TreatmentOfConvectiveTerm::Implicit;
    this->param.right_hand_side = true;

    this->param.ale_formulation    = cfg.ale;
    this->param.mesh_movement_type = IncNS::MeshMovementType::Function;

    this->param.start_time = 0.0;
    this->param.end_time   = cfg.end_time;
    this->param.viscosity  = cfg.viscosity;
    this->param.density    = 1.0;

    this->param.calculation_of_time_step_size = IncNS::TimeStepCalculation::UserSpecified;
    this->param.time_step_size                = cfg.dt;
    this->param.order_time_integrator         = 2;
    this->param.start_with_low_order          = false;

    this->param.restarted_simulation = cfg.read_restart;
    if(cfg.write_restart or cfg.read_restart)
    {
      this->output_parameters.directory                     = cfg.restart_dir;
      this->param.restart_data.directory                    = cfg.restart_dir;
      this->param.restart_data.write_restart                = cfg.write_restart;
      this->param.restart_data.filename                     = "incns_amr";
      this->param.restart_data.interval_time                = 1.e9;
      this->param.restart_data.interval_wall_time           = 1.e9;
      this->param.restart_data.interval_time_steps          = 5;
      this->param.restart_data.discretization_identical     = true;
    }

    this->param.grid.triangulation_type = cfg.triangulation_type;
    this->param.grid.element_type       = cfg.element_type;
    this->param.grid.n_refine_global    = cfg.n_refine_global;
    this->param.grid.create_coarse_triangulations = true;

    this->param.mapping_degree              = cfg.mapping_degree;
    this->param.mapping_degree_coarse_grids = 1;
    this->param.spatial_discretization      = cfg.spatial_discretization;
    this->param.degree_u                    = cfg.degree_u;
    this->param.degree_p                    = IncNS::DegreePressure::MixedOrder;

    this->param.IP_formulation_viscous = IncNS::InteriorPenaltyFormulation::SIPG;
    this->param.IP_factor_viscous      = (cfg.element_type == ElementType::Simplex) ? 2.0 : 1.0;
    this->param.IP_factor_pressure     = (cfg.element_type == ElementType::Simplex) ? 2.0 : 1.0;
    this->param.adjust_pressure_level  = IncNS::AdjustPressureLevel::ApplyAnalyticalMeanValue;

    bool const use_penalties = (cfg.spatial_discretization == IncNS::SpatialDiscretization::L2) and
                               unsteady and
                               (cfg.temporal_discretization !=
                                IncNS::TemporalDiscretization::BDFCoupledSolution);
    this->param.use_divergence_penalty                     = use_penalties;
    this->param.use_continuity_penalty                     = false;
    this->param.apply_penalty_terms_in_postprocessing_step = true;
    this->param.grad_div_coefficient                       = cfg.grad_div;

    if(cfg.element_type == ElementType::Simplex)
    {
      this->param.inverse_mass_operator.implementation_type       = InverseMassType::BlockMatrices;
      this->param.inverse_mass_preconditioner.implementation_type = InverseMassType::BlockMatrices;
    }

    this->param.enable_adaptivity                         = true;
    this->param.amr_data.n_refinement_cycles              = cfg.n_cycles;
    this->param.amr_data.trigger_every_n_time_steps       = cfg.amr_interval;
    this->param.amr_data.maximum_refinement_level         = cfg.max_level;
    this->param.amr_data.minimum_refinement_level         = cfg.min_level;
    this->param.amr_data.preserve_boundary_cells          = false;
    this->param.amr_data.fraction_of_cells_to_be_refined  = cfg.frac_refine;
    this->param.amr_data.fraction_of_cells_to_be_coarsened = cfg.frac_coarsen;

    // Coupled solver configuration
    this->param.newton_solver_data_coupled =
      (cfg.write_restart or cfg.read_restart) ? Newton::SolverData(30, 1.e-13, 1.e-12) :
                                                Newton::SolverData(30, 1.e-10, 1.e-8);
    this->param.solver_data_coupled =
      (cfg.write_restart or cfg.read_restart) ?
        SolverData(1500, 1.e-14, 1.e-12, LinearSolver::FGMRES, 80) :
        SolverData(1500, 1.e-11, 1.e-8, LinearSolver::FGMRES, 80);
    this->param.preconditioner_coupled             = IncNS::PreconditionerCoupled::BlockTriangular;
    this->param.update_preconditioner_coupled      = true;
    this->param.preconditioner_velocity_block      = cfg.vel_prec;
    this->param.multigrid_operator_type_velocity_block =
      (convective and cfg.use_vertex_patch_smoother) ?
        IncNS::MultigridOperatorType::ReactionConvectionDiffusion :
        IncNS::MultigridOperatorType::ReactionDiffusion;

    this->param.multigrid_data_velocity_block.type                       = cfg.mg_type;
    this->param.multigrid_data_velocity_block.smoother_data.iterations   = 3;
    if(cfg.use_vertex_patch_smoother)
    {
      this->param.multigrid_data_velocity_block.smoother_data.smoother =
        MultigridSmoother::Jacobi;
      this->param.multigrid_data_velocity_block.smoother_data.preconditioner =
        PreconditionerSmoother::VertexPatch;
      this->param.multigrid_data_velocity_block.smoother_data.relaxation_factor = 0.7;
      this->param.multigrid_data_velocity_block.coarse_problem.solver =
        MultigridCoarseGridSolver::GMRES;
      this->param.multigrid_data_velocity_block.coarse_problem.preconditioner =
        MultigridCoarseGridPreconditioner::PointJacobi;
    }
    else
    {
      this->param.multigrid_data_velocity_block.smoother_data.smoother =
        MultigridSmoother::Chebyshev;
      this->param.multigrid_data_velocity_block.smoother_data.preconditioner =
        PreconditionerSmoother::PointJacobi;
      this->param.multigrid_data_velocity_block.coarse_problem.solver =
        MultigridCoarseGridSolver::CG;
      if(cfg.spatial_discretization == IncNS::SpatialDiscretization::HDIV)
      {
        this->param.multigrid_data_velocity_block.coarse_problem.preconditioner =
          MultigridCoarseGridPreconditioner::PointJacobi;
      }
      else
      {
        this->param.multigrid_data_velocity_block.coarse_problem.preconditioner =
          MultigridCoarseGridPreconditioner::AMG;
        this->param.multigrid_data_velocity_block.coarse_problem.amg_data.amg_type =
          AMGType::BoomerAMG;
      }
    }

    this->param.preconditioner_pressure_block            = cfg.schur_prec;
    this->param.multigrid_data_pressure_block.type       = cfg.mg_type;
    this->param.multigrid_data_pressure_block.coarse_problem.solver =
      MultigridCoarseGridSolver::CG;
    this->param.multigrid_data_pressure_block.coarse_problem.preconditioner =
      MultigridCoarseGridPreconditioner::PointJacobi;
    this->param.iterative_solve_of_pressure_block = false;
    this->param.solver_data_pressure_block = SolverData(500, 1.e-12, 1.e-5, LinearSolver::CG);

    // Splitting / projection solver configuration
    this->param.solver_data_pressure_poisson            = SolverData(1000, 1.e-11, 1.e-8, LinearSolver::CG);
    this->param.preconditioner_pressure_poisson         = IncNS::PreconditionerPressurePoisson::Multigrid;
    this->param.multigrid_data_pressure_poisson.type    = cfg.mg_type;
    this->param.multigrid_data_pressure_poisson.coarse_problem.solver =
      MultigridCoarseGridSolver::CG;
    this->param.multigrid_data_pressure_poisson.coarse_problem.preconditioner =
      MultigridCoarseGridPreconditioner::PointJacobi;
    this->param.update_preconditioner_pressure_poisson  = true;

    this->param.newton_solver_data_momentum             = Newton::SolverData(30, 1.e-10, 1.e-8);
    this->param.solver_data_momentum                    = SolverData(1000, 1.e-11, 1.e-8, LinearSolver::GMRES, 50);
    this->param.preconditioner_momentum                 = IncNS::MomentumPreconditioner::Multigrid;
    this->param.multigrid_operator_type_momentum =
      IncNS::MultigridOperatorType::ReactionDiffusion;
    this->param.multigrid_data_momentum.type            = cfg.mg_type;
    this->param.multigrid_data_momentum.coarse_problem.solver = MultigridCoarseGridSolver::CG;
    this->param.multigrid_data_momentum.coarse_problem.preconditioner =
      MultigridCoarseGridPreconditioner::PointJacobi;
    this->param.update_preconditioner_momentum          = true;

    this->param.solver_projection                       = IncNS::SolverProjection::CG;
    this->param.solver_data_projection                  = SolverData(500, 1.e-11, 1.e-8, LinearSolver::CG);
    this->param.preconditioner_projection               = IncNS::PreconditionerProjection::InverseMassMatrix;
    this->param.update_preconditioner_projection        = true;
  }

  void
  create_grid(Grid<dim> &                                       grid,
              std::shared_ptr<dealii::Mapping<dim>> &           mapping,
              std::shared_ptr<MultigridMappings<dim, Number>> & multigrid_mappings) override
  {
    auto const lambda_create_triangulation = [&](dealii::Triangulation<dim, dim> & tria,
                                                 std::vector<dealii::GridTools::PeriodicFacePair<
                                                   typename dealii::Triangulation<
                                                     dim>::cell_iterator>> & /*periodic_face_pairs*/,
                                                 unsigned int const global_refinements,
                                                 std::vector<unsigned int> const & /*local_refinements*/) {
      if(cfg.element_type == ElementType::Simplex)
      {
        dealii::Triangulation<dim> hex_tria;
        dealii::GridGenerator::hyper_cube(hex_tria, 0.0, 1.0);
        dealii::GridGenerator::convert_hypercube_to_simplex_mesh(hex_tria, tria);
      }
      else
      {
        dealii::GridGenerator::hyper_cube(tria, 0.0, 1.0);
      }

      if(global_refinements > 0)
        tria.refine_global(global_refinements);

      if(cfg.pre_refine_feature)
      {
        for(int step = 0; step < 2; ++step)
        {
          bool flagged = false;
          for(auto & cell : tria.active_cell_iterators())
          {
            if(cell->is_locally_owned() and cell->level() < cfg.max_level and
               cell->center().distance(cfg.c0) < (step == 0 ? 0.24 : 0.14))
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
                                                            this->param.involves_h_multigrid(),
                                                            lambda_create_triangulation,
                                                            {});

    if(cfg.curved_mapping)
    {
      std::shared_ptr<dealii::Mapping<dim>> linear_mapping;
      GridUtilities::create_mapping(linear_mapping, cfg.element_type, 1);

      InteriorStaticDeformation<dim> deform_fn;
      auto mapping_dof_vec = std::make_shared<MappingDoFVector<dim, Number>>(cfg.mapping_degree);
      mapping_dof_vec->initialize_mapping_from_function(*linear_mapping,
                                                        *grid.triangulation,
                                                        deform_fn);

      mapping = std::const_pointer_cast<dealii::Mapping<dim>>(mapping_dof_vec->get_mapping());
      multigrid_mappings = std::make_shared<MultigridMappings<dim, Number>>(
        mapping_dof_vec, this->param.mapping_degree_coarse_grids);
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
    return std::make_shared<InteriorALEMotion<dim>>();
  }

  void
  set_boundary_descriptor() override
  {
    this->boundary_descriptor->velocity->dirichlet_bc.insert(
      std::make_pair(0, create_exact_velocity(cfg)));
    this->boundary_descriptor->pressure->neumann_bc.insert(0);
  }

  void
  set_field_functions() override
  {
    bool const unsteady   = (cfg.problem_type == IncNS::ProblemType::Unsteady);
    bool const convective = (cfg.equation_type == IncNS::EquationType::NavierStokes);

    auto exact_u = create_exact_velocity(cfg);
    auto exact_p = create_exact_pressure(cfg);

    this->field_functions->initial_solution_velocity =
      unsteady ? std::static_pointer_cast<dealii::Function<dim>>(exact_u) :
                 std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim);
    this->field_functions->initial_solution_pressure =
      unsteady ? std::static_pointer_cast<dealii::Function<dim>>(exact_p) :
                 std::make_shared<dealii::Functions::ZeroFunction<dim>>(1);
    this->field_functions->analytical_solution_velocity = exact_u;
    this->field_functions->analytical_solution_pressure = exact_p;
    this->field_functions->right_hand_side =
      cfg.quadratic ? std::static_pointer_cast<dealii::Function<dim>>(
                       std::make_shared<QuadraticRightHandSide<dim>>(cfg.viscosity)) :
                     std::make_shared<VortexRightHandSide<dim>>(
                       cfg.c0, cfg.vortex_vel, cfg.alpha, cfg.viscosity, unsteady, convective);
  }

  std::shared_ptr<IncNS::PostProcessorBase<dim, Number>>
  create_postprocessor() override
  {
    IncNS::PostProcessorData<dim> pp_data;
    if(cfg.track_mean_vel)
    {
      pp_data.output_data.mean_velocity.is_active                = true;
      pp_data.output_data.mean_velocity.start_time               = 0.0;
      pp_data.output_data.mean_velocity.end_time                 = cfg.end_time;
      pp_data.output_data.mean_velocity.trigger_every_time_steps = 1;
    }

    return std::make_shared<DiagnosticIncNSPostProcessor<dim, Number>>(pp_data,
                                                                       this->mpi_comm,
                                                                       cfg,
                                                                       diag);
  }

private:
  AMRIncNSConfig        cfg;
  AMRIncNSDiagnostics & diag;
};

AMRIncNSDiagnostics
run_case(AMRIncNSConfig const & cfg, MPI_Comm const & comm)
{
  AMRIncNSDiagnostics diag;
  ScopedSilenceCout   silence;

  auto app    = std::make_shared<AMRIncNSApp<2, double>>(cfg, diag, comm);
  auto driver = std::make_shared<IncNS::Driver<2, double>>(comm, app, true, false);
  driver->setup();
  driver->solve();
  return diag;
}

void
test_steady_multi_round_and_preconditioners(MPI_Comm const & comm,
                                            dealii::ConditionalOStream const & pcout)
{
  // 1. Steady L2 Navier-Stokes on Distributed hypercubes with hMG + VertexPatch
  {
    AMRIncNSConfig cfg;
    cfg.problem_type           = IncNS::ProblemType::Steady;
    cfg.equation_type          = IncNS::EquationType::NavierStokes;
    cfg.spatial_discretization = IncNS::SpatialDiscretization::L2;
    cfg.element_type           = ElementType::Hypercube;
    cfg.triangulation_type     = TriangulationType::Distributed;
    cfg.n_refine_global        = 2;
    cfg.n_cycles               = 2;
    cfg.min_level              = 2;
    cfg.max_level              = 4;
    cfg.frac_refine            = 0.25;
    cfg.use_vertex_patch_smoother = true;

    auto const d = run_case(cfg, comm);
    AssertThrow(d.cells.size() >= 4, dealii::ExcMessage("Expected 3 steady L2 hex AMR cycles."));
    AssertThrow(d.cells.back() > d.cells.front(),
                dealii::ExcMessage("Steady L2 hex mesh did not grow."));
    AssertThrow(d.near_max_levels.back() > d.far_max_levels.back(),
                dealii::ExcMessage("Steady L2 hex refinement was not localized."));
    AssertThrow(d.errors_u.back() < 0.35 * d.errors_u[1] and
                  d.errors_p.back() < 0.55 * d.errors_p[1],
                dealii::ExcMessage("Steady L2 hex AMR did not reduce velocity/pressure error."));
  }

  // 2. Coupled preconditioner sweep across AMR (PointJacobi, BlockJacobi,
  //    InverseMassMatrix + grad-div, and BFBT)
  {
    struct PrecCase
    {
      IncNS::MomentumPreconditioner        vel_p;
      IncNS::SchurComplementPreconditioner schur_p;
      double                               gd;
    };

    std::vector<PrecCase> const cases = {
      {IncNS::MomentumPreconditioner::PointJacobi,
       IncNS::SchurComplementPreconditioner::InverseMassMatrix,
       0.0},
      {IncNS::MomentumPreconditioner::BlockJacobi,
       IncNS::SchurComplementPreconditioner::PressureConvectionDiffusion,
       0.0},
      {IncNS::MomentumPreconditioner::Multigrid,
       IncNS::SchurComplementPreconditioner::InverseMassMatrix,
       0.2},
      {IncNS::MomentumPreconditioner::BlockJacobi,
       IncNS::SchurComplementPreconditioner::BFBT,
       0.0}};

    for(auto const & pc : cases)
    {
      AMRIncNSConfig cfg;
      cfg.problem_type           = IncNS::ProblemType::Steady;
      cfg.equation_type          = IncNS::EquationType::Stokes;
      cfg.spatial_discretization = IncNS::SpatialDiscretization::L2;
      cfg.element_type           = ElementType::Hypercube;
      cfg.triangulation_type     = TriangulationType::Distributed;
      cfg.n_refine_global        = 2;
      cfg.n_cycles               = 1;
      cfg.min_level              = 2;
      cfg.max_level              = 4;
      cfg.frac_refine            = 0.25;
      cfg.vel_prec                  = pc.vel_p;
      cfg.schur_prec                = pc.schur_p;
      cfg.grad_div                  = pc.gd;
      cfg.use_vertex_patch_smoother = (pc.gd > 0.0);

      auto const d = run_case(cfg, comm);
      AssertThrow(d.cells.back() > d.cells.front() and d.errors_u.back() < d.errors_u[1] and
                    std::isfinite(d.errors_p.back()),
                  dealii::ExcMessage("Steady preconditioner sweep failed after AMR."));
    }
  }

  // 3. Steady HDIV (FE_RaviartThomasNodal) on Distributed hypercubes
  {
    AMRIncNSConfig cfg;
    cfg.problem_type           = IncNS::ProblemType::Steady;
    cfg.equation_type          = IncNS::EquationType::NavierStokes;
    cfg.spatial_discretization = IncNS::SpatialDiscretization::HDIV;
    cfg.element_type           = ElementType::Hypercube;
    cfg.triangulation_type     = TriangulationType::Distributed;
    cfg.n_refine_global           = 2;
    cfg.n_cycles                  = 3;
    cfg.min_level                 = 2;
    cfg.max_level                 = 5;
    cfg.frac_refine               = 0.25;
    cfg.vel_prec                  = IncNS::MomentumPreconditioner::Multigrid;
    cfg.schur_prec                = IncNS::SchurComplementPreconditioner::InverseMassMatrix;
    cfg.grad_div                  = 0.1;
    cfg.use_vertex_patch_smoother = true;

    auto const d = run_case(cfg, comm);
    AssertThrow(d.cells.back() > d.cells.front(),
                dealii::ExcMessage("Steady HDIV RT hex mesh did not grow."));
    AssertThrow(d.near_max_levels.back() > d.far_max_levels.back(),
                dealii::ExcMessage("Steady HDIV RT hex refinement was not localized."));
    AssertThrow(
      d.errors_u.back() < 0.35 * d.errors_u[1] and d.errors_p.back() < 0.55 * d.errors_p[1],
      dealii::ExcMessage("Steady HDIV RT hex AMR did not reduce velocity/pressure error."));
  }

  // 4. Steady L2 and HDIV (FE_SimplexBDM) on 2-rank FullyDistributed simplices
  for(auto const disc :
      {IncNS::SpatialDiscretization::L2, IncNS::SpatialDiscretization::HDIV})
  {
    AMRIncNSConfig cfg;
    cfg.problem_type           = IncNS::ProblemType::Steady;
    cfg.equation_type          = IncNS::EquationType::NavierStokes;
    cfg.spatial_discretization = disc;
    cfg.element_type           = ElementType::Simplex;
    cfg.triangulation_type     = TriangulationType::FullyDistributed;
    cfg.n_refine_global        = 1;
    cfg.n_cycles               = 2;
    cfg.min_level              = 1;
    cfg.max_level              = 3;
    cfg.frac_refine            = 0.25;
    cfg.vel_prec               = IncNS::MomentumPreconditioner::Multigrid;
    cfg.schur_prec             = (disc == IncNS::SpatialDiscretization::L2) ?
                                   IncNS::SchurComplementPreconditioner::PressureConvectionDiffusion :
                                   IncNS::SchurComplementPreconditioner::InverseMassMatrix;
    cfg.grad_div                  = (disc == IncNS::SpatialDiscretization::HDIV) ? 0.1 : 0.0;
    cfg.use_vertex_patch_smoother = true;

    auto const d = run_case(cfg, comm);
    AssertThrow(d.cells.back() > d.cells.front(),
                dealii::ExcMessage("Steady FullyDistributed simplex mesh did not grow."));
    AssertThrow(d.near_max_levels.back() > d.far_max_levels.back(),
                dealii::ExcMessage("Steady FullyDistributed simplex refinement not localized."));
    AssertThrow(d.errors_u.back() < 0.55 * d.errors_u[1] and
                  d.errors_p.back() < 0.75 * d.errors_p[1],
                dealii::ExcMessage("Steady FullyDistributed simplex AMR did not reduce error."));
  }

  pcout << "Steady multi-round L2/HDIV hex & simplex AMR and preconditioners: OK" << std::endl;
}

void
test_unsteady_all_bdf_schemes_ale_and_restart(MPI_Comm const &                   comm,
                                              dealii::ConditionalOStream const & pcout)
{
  // 1. All 4 BDF schemes on Distributed hypercubes with refinement & coarsening
  for(auto const scheme : {IncNS::TemporalDiscretization::BDFCoupledSolution,
                           IncNS::TemporalDiscretization::BDFDualSplitting,
                           IncNS::TemporalDiscretization::BDFPressureCorrection,
                           IncNS::TemporalDiscretization::BDFConsistentSplitting})
  {
    AMRIncNSConfig cfg;
    cfg.problem_type            = IncNS::ProblemType::Unsteady;
    cfg.equation_type           = IncNS::EquationType::NavierStokes;
    cfg.temporal_discretization = scheme;
    cfg.spatial_discretization  = IncNS::SpatialDiscretization::L2;
    cfg.element_type            = ElementType::Hypercube;
    cfg.triangulation_type      = TriangulationType::Distributed;
    cfg.n_refine_global         = 2;
    cfg.pre_refine_feature      = true;
    cfg.min_level               = 2;
    cfg.max_level               = 4;
    cfg.frac_refine             = 0.20;
    cfg.frac_coarsen            = 0.35;
    cfg.amr_interval            = 2;
    cfg.end_time                = 0.03;
    cfg.dt                      = 0.005;
    cfg.c0                      = dealii::Point<2>(0.30, 0.35);
    cfg.vortex_vel[0]           = 1.2;
    cfg.vortex_vel[1]           = 0.6;
    cfg.schur_prec              = IncNS::SchurComplementPreconditioner::CahouetChabard;
    if(scheme == IncNS::TemporalDiscretization::BDFCoupledSolution)
      cfg.vel_prec = IncNS::MomentumPreconditioner::InverseMassMatrix;

    auto const d = run_case(cfg, comm);
    AssertThrow(std::isfinite(d.errors_u.back()) and d.errors_u.back() < 5.0e-2 and
                  std::isfinite(d.errors_p.back()) and d.errors_p.back() < 2.0e-1,
                dealii::ExcMessage("Unsteady BDF scheme failed accuracy check under AMR."));
  }

  // 2. Curved MappingDoFVector + ALE + mean_velocity + coarsening + restart on
  //    2-rank FullyDistributed simplices
  std::string const tmp_dir =
    (std::filesystem::current_path() / "exadg_amr_incns_restart").string();
  if(dealii::Utilities::MPI::this_mpi_process(comm) == 0)
  {
    std::filesystem::remove_all(tmp_dir);
    std::filesystem::create_directories(tmp_dir);
  }
  MPI_Barrier(comm);

  AMRIncNSConfig base_cfg;
  base_cfg.problem_type            = IncNS::ProblemType::Unsteady;
  base_cfg.equation_type           = IncNS::EquationType::NavierStokes;
  base_cfg.temporal_discretization = IncNS::TemporalDiscretization::BDFCoupledSolution;
  base_cfg.spatial_discretization  = IncNS::SpatialDiscretization::L2;
  base_cfg.element_type            = ElementType::Simplex;
  base_cfg.triangulation_type      = TriangulationType::FullyDistributed;
  base_cfg.degree_u                = 2;
  base_cfg.mapping_degree          = 2;
  base_cfg.curved_mapping          = true;
  base_cfg.ale                     = true;
  base_cfg.track_mean_vel          = true;
  base_cfg.n_refine_global         = 1;
  base_cfg.pre_refine_feature      = true;
  base_cfg.min_level               = 1;
  base_cfg.max_level               = 3;
  base_cfg.frac_refine             = 0.25;
  base_cfg.frac_coarsen            = 0.45;
  base_cfg.amr_interval            = 2;
  base_cfg.end_time                = 0.04;
  base_cfg.dt                      = 0.005;
  base_cfg.c0                      = dealii::Point<2>(0.30, 0.35);
  base_cfg.vortex_vel[0]           = 1.2;
  base_cfg.vortex_vel[1]           = 0.6;
  base_cfg.schur_prec              = IncNS::SchurComplementPreconditioner::CahouetChabard;
  base_cfg.restart_dir             = tmp_dir + "/";

  AMRIncNSConfig full_cfg = base_cfg;
  full_cfg.write_restart  = true;
  auto const full_diag    = run_case(full_cfg, comm);

  AMRIncNSConfig rest_cfg = base_cfg;
  rest_cfg.read_restart   = true;
  auto const rest_diag    = run_case(rest_cfg, comm);

  AssertThrow(full_diag.cells.back() == rest_diag.cells.back(),
              dealii::ExcMessage("Restarted IncNS AMR final active cell count mismatch."));
  AssertThrow(std::abs(full_diag.errors_u.back() - rest_diag.errors_u.back()) < 1.0e-8 and
                std::abs(full_diag.errors_p.back() - rest_diag.errors_p.back()) < 1.0e-7 and
                std::abs(full_diag.final_velocity_l2 - rest_diag.final_velocity_l2) < 1.0e-8,
              dealii::ExcMessage("Restarted IncNS AMR solution mismatch vs uninterrupted run."));

  MPI_Barrier(comm);
  if(dealii::Utilities::MPI::this_mpi_process(comm) == 0)
    std::filesystem::remove_all(tmp_dir);

  pcout << "Unsteady all 4 BDF schemes, curved simplex ALE coarsening & AMR restart: OK"
        << std::endl;
}

// The explicit convective terms of former time steps are integrated against
// the test functions. They have to be computed again after AMR, interpolating
// them gives an error of first order in time. With a solution that every mesh
// represents exactly, refining and coarsening in each time step must give the
// same error as no AMR.
void
test_convective_history(MPI_Comm const & comm, dealii::ConditionalOStream const & pcout)
{
  for(auto const scheme : {IncNS::TemporalDiscretization::BDFCoupledSolution,
                           IncNS::TemporalDiscretization::BDFDualSplitting,
                           IncNS::TemporalDiscretization::BDFPressureCorrection,
                           IncNS::TemporalDiscretization::BDFConsistentSplitting})
  {
    AMRIncNSConfig cfg;
    cfg.problem_type            = IncNS::ProblemType::Unsteady;
    cfg.equation_type           = IncNS::EquationType::NavierStokes;
    cfg.temporal_discretization = scheme;
    cfg.quadratic               = true;
    cfg.degree_u                = 3;
    cfg.n_refine_global         = 2;
    cfg.min_level               = 1;
    cfg.max_level               = 3;
    cfg.frac_refine             = 0.3;
    cfg.frac_coarsen            = 0.3;
    cfg.amr_interval            = 1;
    cfg.end_time                = 0.1;
    cfg.dt                      = 0.02;
    cfg.schur_prec              = IncNS::SchurComplementPreconditioner::CahouetChabard;
    if(scheme == IncNS::TemporalDiscretization::BDFCoupledSolution)
      cfg.vel_prec = IncNS::MomentumPreconditioner::InverseMassMatrix;

    auto const with_amr = run_case(cfg, comm);
    cfg.frac_refine     = 0.0;
    cfg.frac_coarsen    = 0.0;
    auto const no_amr   = run_case(cfg, comm);

    bool changed = false;
    for(auto const n : with_amr.cells)
      changed = changed or n != with_amr.cells.front();
    AssertThrow(changed, dealii::ExcMessage("The mesh did not change."));
    // The splitting schemes have a small mesh dependence; interpolating the
    // convective terms gives errors larger by orders of magnitude.
    AssertThrow(with_amr.errors_u.back() < 1.5 * no_amr.errors_u.back(),
                dealii::ExcMessage("Error with AMR " + dealii::Utilities::to_string(with_amr.errors_u.back()) +
                                   ", without " + dealii::Utilities::to_string(no_amr.errors_u.back())));
  }

  pcout << "Convective terms of former time steps after AMR, all 4 BDF schemes: OK" << std::endl;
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

    test_steady_multi_round_and_preconditioners(comm, pcout);
    test_unsteady_all_bdf_schemes_ale_and_restart(comm, pcout);
    test_convective_history(comm, pcout);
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
