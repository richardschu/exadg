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
 * coarsening) in the structure module:
 *  1. Stationary multi-round AMR for finite-strain CompressibleNeoHookean
 *     hyperelasticity on Distributed hypercubes (including Multigrid with
 *     VertexPatch smoother, PointJacobi, AdditiveSchwarz, and AMG) and
 *     FullyDistributed simplices.
 *  2. Quasi-static load-stepping AMR on Distributed hypercubes.
 *  3. Unsteady GeneralizedAlpha AMR for a translating deformation pulse on
 *     curved (MappingDoFVector) 2-rank FullyDistributed simplices with
 *     simultaneous local coarsening and refinement plus AMR write/read restart.
 *  4. Unsteady incompressible BDFConsistentSplitting AMR for an exact
 *     isochoric finite-strain deformation and localized pressure pulse with
 *     multi-field (u, p) Kelly estimation and AMR write/read restart.
 */

// C/C++
#include <cmath>
#include <filesystem>
#include <functional>
#include <iostream>
#include <sstream>

// deal.II
#include <deal.II/base/function.h>
#include <deal.II/base/mpi.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/numerics/vector_tools.h>

// ExaDG
#include <exadg/grid/mapping_dof_vector.h>
#include <exadg/operators/quadrature.h>
#include <exadg/structure/driver.h>
#include <exadg/structure/material/library/compressible_neo_hookean.h>
#include <exadg/structure/material/library/incompressible_neo_hookean.h>
#include <exadg/structure/postprocessor/postprocessor.h>
#include <exadg/structure/spatial_discretization/operators/consistent_splitting_operators.h>
#include <exadg/structure/user_interface/application_base.h>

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

enum class TimeDependenceMode
{
  Steady,
  QuasiStaticLinearRamp,
  UnsteadyTranslating
};

template<int dim>
struct CompressibleNeoHookeanMMS
{
  double                 mu        = 2.0;
  double                 lambda    = 1.5;
  double                 rho0      = 1.0;
  double                 amplitude = 0.04;
  double                 alpha     = 30.0;
  dealii::Point<dim>     c0;
  dealii::Tensor<1, dim> vel;
  dealii::Tensor<1, dim> dir;
  TimeDependenceMode     mode = TimeDependenceMode::Steady;

  dealii::Point<dim>
  center(double const t) const
  {
    dealii::Point<dim> c = c0;
    if(mode == TimeDependenceMode::UnsteadyTranslating)
    {
      for(unsigned int d = 0; d < dim; ++d)
        c[d] += vel[d] * t;
    }
    return c;
  }

  double
  amp(double const t) const
  {
    if(mode == TimeDependenceMode::QuasiStaticLinearRamp)
      return amplitude * t;
    return amplitude;
  }

  dealii::Tensor<1, dim>
  u(dealii::Point<dim> const & X, double const t) const
  {
    auto const   c = center(t);
    double const g = amp(t) * std::exp(-alpha * c.distance_square(X));
    return g * dir;
  }

  dealii::Tensor<1, dim>
  v(dealii::Point<dim> const & X, double const t) const
  {
    if(mode != TimeDependenceMode::UnsteadyTranslating)
      return dealii::Tensor<1, dim>();

    auto const   c = center(t);
    double const g = amp(t) * std::exp(-alpha * c.distance_square(X));
    double       s = 0.0;
    for(unsigned int d = 0; d < dim; ++d)
      s += 2.0 * alpha * (X[d] - c[d]) * vel[d];
    return (s * g) * dir;
  }

  dealii::Tensor<1, dim>
  a(dealii::Point<dim> const & X, double const t) const
  {
    if(mode != TimeDependenceMode::UnsteadyTranslating)
      return dealii::Tensor<1, dim>();

    auto const   c  = center(t);
    double const g  = amp(t) * std::exp(-alpha * c.distance_square(X));
    double       rv = 0.0;
    double       v2 = 0.0;
    for(unsigned int d = 0; d < dim; ++d)
    {
      rv += (X[d] - c[d]) * vel[d];
      v2 += vel[d] * vel[d];
    }
    double const ddg = (-2.0 * alpha * v2 + 4.0 * alpha * alpha * rv * rv) * g;
    return ddg * dir;
  }

  dealii::Tensor<1, dim>
  body_force(dealii::Point<dim> const & X, double const t) const
  {
    auto const   c = center(t);
    double const g = amp(t) * std::exp(-alpha * c.distance_square(X));

    dealii::Tensor<1, dim> grad_g;
    dealii::Tensor<2, dim> hess_g;
    for(unsigned int j = 0; j < dim; ++j)
    {
      double const rj = X[j] - c[j];
      grad_g[j]       = -2.0 * alpha * rj * g;
      for(unsigned int k = 0; k < dim; ++k)
      {
        double const rk = X[k] - c[k];
        hess_g[j][k] = ((j == k ? -2.0 * alpha : 0.0) + 4.0 * alpha * alpha * rj * rk) * g;
      }
    }

    dealii::Tensor<2, dim> F;
    for(unsigned int i = 0; i < dim; ++i)
    {
      F[i][i] = 1.0;
      for(unsigned int j = 0; j < dim; ++j)
        F[i][j] += dir[i] * grad_g[j];
    }

    double const                 J     = dealii::determinant(F);
    double const                 log_J = std::log(J);
    dealii::Tensor<2, dim> const F_inv = dealii::invert(F);
    dealii::Tensor<2, dim> const B     = dealii::transpose(F_inv);

    // P = mu * F + (2 * lambda * log(J) - mu) * F^{-T}
    dealii::Tensor<1, dim> div_P;
    for(unsigned int j = 0; j < dim; ++j)
    {
      // H_{pq} = d^2 u_p / (dX_q dX_j)
      dealii::Tensor<2, dim> H;
      for(unsigned int p = 0; p < dim; ++p)
        for(unsigned int q = 0; q < dim; ++q)
          H[p][q] = dir[p] * hess_g[q][j];

      double d_log_J = 0.0;
      for(unsigned int p = 0; p < dim; ++p)
        for(unsigned int q = 0; q < dim; ++q)
          d_log_J += B[p][q] * H[p][q];

      for(unsigned int i = 0; i < dim; ++i)
      {
        double dB_ij = 0.0;
        for(unsigned int p = 0; p < dim; ++p)
          for(unsigned int q = 0; q < dim; ++q)
            dB_ij -= B[p][j] * H[p][q] * B[i][q];

        div_P[i] +=
          mu * H[i][j] + 2.0 * lambda * d_log_J * B[i][j] + (2.0 * lambda * log_J - mu) * dB_ij;
      }
    }

    return rho0 * a(X, t) - div_P;
  }
};

struct IncompressibleConsistentSplittingMMS2D
{
  double           mu    = 3.0;
  double           rho0  = 1.0;
  double           amp0  = 0.035;
  double           omega = 2.0;
  double           alpha = 26.0;
  dealii::Point<2> c0    = dealii::Point<2>(0.35, 0.35);

  void
  A_vals(double const t, double & A, double & dA, double & ddA) const
  {
    A   = amp0 * (0.5 + 0.5 * std::sin(omega * t));
    dA  = 0.5 * amp0 * omega * std::cos(omega * t);
    ddA = -0.5 * amp0 * omega * omega * std::sin(omega * t);
  }

  void
  g1_vals(double const y, double & g, double & dg, double & ddg) const
  {
    double const r = y - c0[1];
    g              = std::exp(-alpha * r * r);
    dg             = -2.0 * alpha * r * g;
    ddg            = (-2.0 * alpha + 4.0 * alpha * alpha * r * r) * g;
  }

  void
  g2_vals(double const z, double & g, double & dg, double & ddg) const
  {
    double const r = z - c0[0];
    g              = std::exp(-alpha * r * r);
    dg             = -2.0 * alpha * r * g;
    ddg            = (-2.0 * alpha + 4.0 * alpha * alpha * r * r) * g;
  }

  dealii::Tensor<1, 2>
  u(dealii::Point<2> const & X, double const t) const
  {
    double A, dA, ddA;
    A_vals(t, A, dA, ddA);
    double g1, dg1, ddg1;
    g1_vals(X[1], g1, dg1, ddg1);
    double const xi1 = X[0] + A * g1;
    double       g2, dg2, ddg2;
    g2_vals(xi1, g2, dg2, ddg2);

    dealii::Tensor<1, 2> res;
    res[0] = A * g1;
    res[1] = A * g2;
    return res;
  }

  dealii::Tensor<1, 2>
  v(dealii::Point<2> const & X, double const t) const
  {
    double A, dA, ddA;
    A_vals(t, A, dA, ddA);
    double g1, dg1, ddg1;
    g1_vals(X[1], g1, dg1, ddg1);
    double const xi1  = X[0] + A * g1;
    double const dxi1 = dA * g1;
    double       g2, dg2, ddg2;
    g2_vals(xi1, g2, dg2, ddg2);

    dealii::Tensor<1, 2> res;
    res[0] = dxi1;
    res[1] = dA * g2 + A * dg2 * dxi1;
    return res;
  }

  dealii::Tensor<1, 2>
  a(dealii::Point<2> const & X, double const t) const
  {
    double A, dA, ddA;
    A_vals(t, A, dA, ddA);
    double g1, dg1, ddg1;
    g1_vals(X[1], g1, dg1, ddg1);
    double const xi1   = X[0] + A * g1;
    double const dxi1  = dA * g1;
    double const ddxi1 = ddA * g1;
    double       g2, dg2, ddg2;
    g2_vals(xi1, g2, dg2, ddg2);

    dealii::Tensor<1, 2> res;
    res[0] = ddxi1;
    res[1] = ddA * g2 + 2.0 * dA * dg2 * dxi1 + A * (ddg2 * dxi1 * dxi1 + dg2 * ddxi1);
    return res;
  }

  dealii::Tensor<2, 2>
  F(dealii::Point<2> const & X, double const t) const
  {
    double A, dA, ddA;
    A_vals(t, A, dA, ddA);
    double g1, dg1, ddg1;
    g1_vals(X[1], g1, dg1, ddg1);
    double const xi1 = X[0] + A * g1;
    double       g2, dg2, ddg2;
    g2_vals(xi1, g2, dg2, ddg2);

    dealii::Tensor<2, 2> res;
    res[0][0] = 1.0;
    res[0][1] = A * dg1;
    res[1][0] = A * dg2;
    res[1][1] = 1.0 + (A * dg1) * (A * dg2);
    return res;
  }

  double
  p(dealii::Point<2> const & X, double const t) const
  {
    return mu + 0.6 * mu * std::cos(omega * t) * std::exp(-alpha * c0.distance_square(X));
  }

  dealii::Tensor<1, 2>
  body_force(dealii::Point<2> const & X, double const t) const
  {
    double A, dA, ddA;
    A_vals(t, A, dA, ddA);
    double g1, dg1, ddg1;
    g1_vals(X[1], g1, dg1, ddg1);
    double const xi1 = X[0] + A * g1;
    double       g2, dg2, ddg2;
    g2_vals(xi1, g2, dg2, ddg2);

    double const xi1_y  = A * dg1;
    double const xi1_yy = A * ddg1;
    double const u1_xx  = A * ddg2;
    double const u1_yy  = A * (ddg2 * xi1_y * xi1_y + dg2 * xi1_yy);

    dealii::Tensor<1, 2> lap_u;
    lap_u[0] = xi1_yy;
    lap_u[1] = u1_xx + u1_yy;

    double const         ep = 0.6 * mu * std::cos(omega * t) * std::exp(-alpha * c0.distance_square(X));
    dealii::Tensor<1, 2> gp;
    gp[0] = -2.0 * alpha * (X[0] - c0[0]) * ep;
    gp[1] = -2.0 * alpha * (X[1] - c0[1]) * ep;

    dealii::Tensor<2, 2> const H = Structure::compute_cofactor<2, double>(F(X, t));
    return rho0 * a(X, t) - mu * lap_u + H * gp;
  }

  dealii::Tensor<1, 2>
  traction(dealii::Point<2> const & X, dealii::Tensor<1, 2> const & N, double const t) const
  {
    dealii::Tensor<2, 2> const Fv = F(X, t);
    dealii::Tensor<2, 2> const Hv = Structure::compute_cofactor<2, double>(Fv);
    return (mu * Fv - p(X, t) * Hv) * N;
  }
};

template<int dim>
class VectorCallbackFunction : public dealii::Function<dim>
{
public:
  using Callback = std::function<dealii::Tensor<1, dim>(dealii::Point<dim> const &, double)>;

  explicit VectorCallbackFunction(Callback cb_in) : dealii::Function<dim>(dim), cb(std::move(cb_in))
  {
  }

  double
  value(dealii::Point<dim> const & pt, unsigned int const c) const override
  {
    return cb(pt, this->get_time())[c];
  }

private:
  Callback cb;
};

template<int dim>
class ScalarCallbackFunction : public dealii::Function<dim>
{
public:
  using Callback = std::function<double(dealii::Point<dim> const &, double)>;

  explicit ScalarCallbackFunction(Callback cb_in) : dealii::Function<dim>(1), cb(std::move(cb_in))
  {
  }

  double
  value(dealii::Point<dim> const & pt, unsigned int const /*c*/ = 0) const override
  {
    return cb(pt, this->get_time());
  }

private:
  Callback cb;
};

template<int dim>
class CurvedDomainDisplacement : public dealii::Function<dim>
{
public:
  explicit CurvedDomainDisplacement(double const amp_in)
    : dealii::Function<dim>(dim), amp(amp_in)
  {
  }

  double
  value(dealii::Point<dim> const & p, unsigned int const component) const override
  {
    double prod = 1.0;
    for(unsigned int d = 0; d < dim; ++d)
      prod *= (1.0 - p[d] * p[d]);
    return (component == 0 ? amp : -0.6 * amp) * prod;
  }

private:
  double amp;
};

template<int dim, typename Number>
class DiagnosticPostProcessor : public Structure::PostProcessor<dim, Number>
{
public:
  using VectorType = typename Structure::PostProcessor<dim, Number>::VectorType;

  DiagnosticPostProcessor(MPI_Comm const &                        comm_in,
                          std::shared_ptr<dealii::Function<dim>> exact_u_in,
                          dealii::Point<dim> const &              c0_probe_in = dealii::Point<dim>(),
                          double const                            probe_radius_in = 0.0)
    : Structure::PostProcessor<dim, Number>(Structure::PostProcessorData<dim>(), comm_in),
      comm(comm_in),
      exact_u(std::move(exact_u_in)),
      c0_probe(c0_probe_in),
      probe_radius(probe_radius_in)
  {
  }

  void
  setup(Structure::Operator<dim, Number> const & pde_operator_in,
        bool const                               restarted_simulation) override
  {
    Structure::PostProcessor<dim, Number>::setup(pde_operator_in, restarted_simulation);
    op = &pde_operator_in;
  }

  void
  setup_after_coarsening_and_refinement() override
  {
    Structure::PostProcessor<dim, Number>::setup_after_coarsening_and_refinement();
    ++n_amr_rebuilds;
  }

  void
  do_postprocessing(VectorType const &     solution,
                    bool const             errors_only      = false,
                    double const           time             = 0.0,
                    types::time_step const time_step_number = numbers::steady_timestep) override
  {
    (void)time_step_number;
    if(errors_only)
      return;

    auto const & dof_handler = op->get_dof_handler();
    auto const & tria        = dof_handler.get_triangulation();

    exact_u->set_time(time);

    VectorType ghosted;
    ghosted.reinit(dof_handler.locally_owned_dofs(),
                   dealii::DoFTools::extract_locally_relevant_dofs(dof_handler),
                   comm);
    ghosted.copy_locally_owned_data_from(solution);
    op->get_affine_constraints_periodicity_and_hanging_nodes().distribute(ghosted);
    ghosted.update_ghost_values();

    std::shared_ptr<dealii::Quadrature<dim>> const quad =
      create_quadrature<dim>(get_element_type(tria), dof_handler.get_fe().degree + 2);

    dealii::Vector<double> diff_per_cell(tria.n_active_cells());
    dealii::VectorTools::integrate_difference(op->get_mapping(),
                                              dof_handler,
                                              ghosted,
                                              *exact_u,
                                              diff_per_cell,
                                              *quad,
                                              dealii::VectorTools::L2_norm);

    double const l2_error =
      dealii::VectorTools::compute_global_error(tria, diff_per_cell, dealii::VectorTools::L2_norm);

    cycle_errors.push_back(l2_error);
    cycle_cells.push_back(tria.n_global_active_cells());
    cycle_dofs.push_back(dof_handler.n_dofs());

    if(probe_radius > 0.0)
    {
      int local_max_level = -1;
      for(auto const & cell : tria.active_cell_iterators())
      {
        if(cell->is_locally_owned() and cell->center().distance(c0_probe) < probe_radius)
          local_max_level = std::max(local_max_level, cell->level());
      }
      c0_region_max_levels.push_back(dealii::Utilities::MPI::max(local_max_level, comm));
    }
  }

  MPI_Comm                               comm;
  Structure::Operator<dim, Number> const * op = nullptr;
  std::shared_ptr<dealii::Function<dim>> exact_u;
  dealii::Point<dim>                     c0_probe;
  double                                 probe_radius   = 0.0;
  unsigned int                           n_amr_rebuilds = 0;

  std::vector<double>                          cycle_errors;
  std::vector<dealii::types::global_cell_index> cycle_cells;
  std::vector<dealii::types::global_dof_index>  cycle_dofs;
  std::vector<int>                             c0_region_max_levels;
};

struct StructureAMRConfig
{
  Structure::ProblemType                problem_type = Structure::ProblemType::Steady;
  Structure::TemporalDiscretizationScheme temporal_scheme =
    Structure::TemporalDiscretizationScheme::GeneralizedAlpha;
  TriangulationType         triangulation_type = TriangulationType::Distributed;
  ElementType               element_type       = ElementType::Hypercube;
  unsigned int              degree             = 2;
  unsigned int              n_refine_global    = 2;
  Structure::Preconditioner preconditioner     = Structure::Preconditioner::Multigrid;
  PreconditionerSmoother    mg_smoother_prec   = PreconditionerSmoother::PointJacobi;

  bool         enable_adaptivity   = true;
  bool         curved_mesh         = false;
  bool         pre_refine_near_c0  = false;
  unsigned int n_refinement_cycles = 2;
  unsigned int trigger_every_n     = 1;
  int          max_level           = 4;
  int          min_level           = 1;
  double       frac_refine         = 0.30;
  double       frac_coarsen        = 0.05;

  double load_increment = 0.5;
  double start_time     = 0.0;
  double end_time       = 0.24;
  double dt             = 0.03;

  bool        write_restart            = false;
  bool        read_restart             = false;
  std::string restart_dir              = "";
  std::string restart_file             = "";
  unsigned int restart_interval_steps  = 5;
};

template<int dim, typename Number = double>
class StructureAMRApplication : public Structure::ApplicationBase<dim, Number>
{
public:
  StructureAMRApplication(StructureAMRConfig const & cfg_in, MPI_Comm const & comm)
    : Structure::ApplicationBase<dim, Number>("", comm), cfg(cfg_in)
  {
    if(cfg.problem_type == Structure::ProblemType::Steady)
    {
      mms.mode      = TimeDependenceMode::Steady;
      mms.c0        = dealii::Point<dim>(0.35, 0.35);
      mms.amplitude = 0.04;
      mms.alpha     = 32.0;
    }
    else if(cfg.problem_type == Structure::ProblemType::QuasiStatic)
    {
      mms.mode      = TimeDependenceMode::QuasiStaticLinearRamp;
      mms.c0        = dealii::Point<dim>(0.35, 0.35);
      mms.amplitude = 0.04;
      mms.alpha     = 32.0;
    }
    else
    {
      mms.mode      = TimeDependenceMode::UnsteadyTranslating;
      mms.c0        = dealii::Point<dim>(-0.45, -0.35);
      mms.vel[0]    = 2.4;
      mms.vel[1]    = 1.8;
      mms.amplitude = 0.03;
      mms.alpha     = 30.0;
    }
    mms.dir[0] = 1.0;
    if constexpr(dim >= 2)
      mms.dir[1] = 0.5;
  }

  void
  parse_parameters() override
  {
  }

  std::shared_ptr<DiagnosticPostProcessor<dim, Number>>
  get_diagnostics() const
  {
    return diag_pp;
  }

private:
  void
  set_parameters() override
  {
    this->param.problem_type            = cfg.problem_type;
    this->param.temporal_discretization = cfg.temporal_scheme;
    this->param.large_deformation       = true;
    this->param.body_force              = true;
    this->param.pull_back_body_force    = false;
    this->param.pull_back_traction      = false;
    this->param.density                 = (cfg.temporal_scheme ==
                           Structure::TemporalDiscretizationScheme::BDFConsistentSplitting) ?
                                            split_mms.rho0 :
                                            mms.rho0;

    this->param.grid.triangulation_type     = cfg.triangulation_type;
    this->param.grid.element_type           = cfg.element_type;
    this->param.grid.n_refine_global        = cfg.n_refine_global;
    this->param.grid.keep_serial_triangulation =
      cfg.triangulation_type == TriangulationType::FullyDistributed;
    this->param.grid.create_coarse_triangulations =
      (cfg.preconditioner == Structure::Preconditioner::Multigrid);
    this->param.degree                      = cfg.degree;
    this->param.mapping_degree              = cfg.curved_mesh ? 2 : 1;
    this->param.mapping_degree_coarse_grids = 1;

    this->param.load_increment = cfg.load_increment;
    this->param.start_time     = cfg.start_time;
    this->param.end_time       = cfg.end_time;
    this->param.time_step_size = cfg.dt;
    this->param.gen_alpha_type = GenAlphaType::BossakAlpha;
    this->param.spectral_radius = 0.8;

    this->param.bdf_order                                   = 2;
    this->param.bdf_start_with_low_order                    = false;
    this->param.pressure_degree                             = Structure::PressureDegree::MixedOrder;
    this->param.splitting_leray_factor                      = 0.75;
    this->param.splitting_volume_penalty_factor             = 0.25;
    this->param.splitting_augmented_lagrangian_factor       = 2.0;
    this->param.pressure_solver_data = SolverData(1000, 1.e-12, 1.e-9, LinearSolver::CG, 50);
    this->param.pressure_preconditioner = Structure::Preconditioner::PointJacobi;

    this->param.newton_solver_data = Newton::SolverData(30, 1.e-10, 1.e-9);
    this->param.solver_data        = SolverData(2000,
                                         1.e-12,
                                         1.e-8,
                                         (cfg.temporal_scheme ==
                                          Structure::TemporalDiscretizationScheme::BDFConsistentSplitting) ?
                                           LinearSolver::GMRES :
                                           LinearSolver::CG,
                                         60);
    this->param.preconditioner     = cfg.preconditioner;
    this->param.update_preconditioner                  = true;
    this->param.update_preconditioner_every_time_steps = 1;
    this->param.update_preconditioner_every_newton_iterations = 1;

    if(cfg.preconditioner == Structure::Preconditioner::Multigrid)
    {
      this->param.multigrid_data.type                    = MultigridType::hMG;
      this->param.multigrid_data.smoother_data.smoother  = MultigridSmoother::Chebyshev;
      this->param.multigrid_data.smoother_data.preconditioner = cfg.mg_smoother_prec;
      this->param.multigrid_data.smoother_data.iterations     = 4;
      this->param.multigrid_data.coarse_problem.solver        = MultigridCoarseGridSolver::CG;
      this->param.multigrid_data.coarse_problem.preconditioner =
        MultigridCoarseGridPreconditioner::PointJacobi;
    }
    else if(cfg.preconditioner == Structure::Preconditioner::AMG)
    {
      this->param.use_matrix_based_operator = true;
#if defined(DEAL_II_WITH_TRILINOS)
      this->param.sparse_matrix_type                        = SparseMatrixType::Trilinos;
      this->param.multigrid_data.coarse_problem.amg_data.amg_type = AMGType::ML;
#elif defined(DEAL_II_WITH_PETSC)
      this->param.sparse_matrix_type                        = SparseMatrixType::PETSc;
      this->param.multigrid_data.coarse_problem.amg_data.amg_type = AMGType::BoomerAMG;
#endif
    }

    this->param.enable_adaptivity                          = cfg.enable_adaptivity;
    this->param.amr_data.n_refinement_cycles               = cfg.n_refinement_cycles;
    this->param.amr_data.trigger_every_n_time_steps        = cfg.trigger_every_n;
    this->param.amr_data.maximum_refinement_level          = cfg.max_level;
    this->param.amr_data.minimum_refinement_level          = cfg.min_level;
    this->param.amr_data.marking_strategy                  = AMRMarkingStrategy::FixedNumber;
    this->param.amr_data.fraction_of_cells_to_be_refined   = cfg.frac_refine;
    this->param.amr_data.fraction_of_cells_to_be_coarsened = cfg.frac_coarsen;

    if(cfg.write_restart or cfg.read_restart)
    {
      this->param.restarted_simulation                  = cfg.read_restart;
      this->param.restart_data.write_restart            = cfg.write_restart;
      this->param.restart_data.directory                = cfg.restart_dir;
      this->param.restart_data.filename                 = cfg.restart_file;
      this->param.restart_data.interval_time            = 1.e9;
      this->param.restart_data.interval_wall_time       = 1.e9;
      this->param.restart_data.interval_time_steps      = cfg.restart_interval_steps;
      this->param.restart_data.discretization_identical = true;
    }
  }

  void
  create_grid(Grid<dim> &                                       grid,
              std::shared_ptr<dealii::Mapping<dim>> &           mapping,
              std::shared_ptr<MultigridMappings<dim, Number>> & multigrid_mappings) override
  {
    bool const unit_square =
      (cfg.problem_type != Structure::ProblemType::Unsteady) or
      (cfg.temporal_scheme == Structure::TemporalDiscretizationScheme::BDFConsistentSplitting);
    double const left      = unit_square ? 0.0 : -1.0;
    double const right     = 1.0;
    bool const   colorize  =
      (cfg.temporal_scheme == Structure::TemporalDiscretizationScheme::BDFConsistentSplitting);

    auto const lambda_create_triangulation =
      [&](dealii::Triangulation<dim, dim> &                        tria,
          std::vector<dealii::GridTools::PeriodicFacePair<
            typename dealii::Triangulation<dim>::cell_iterator>> & periodic_face_pairs,
          unsigned int const                                       global_refinements,
          std::vector<unsigned int> const &                        vector_local_refinements) {
        (void)periodic_face_pairs;
        (void)vector_local_refinements;

        if(cfg.element_type == ElementType::Simplex)
        {
          dealii::GridGenerator::subdivided_hyper_cube_with_simplices(
            tria, unit_square ? 2 : 3, left, right, colorize);
        }
        else
        {
          dealii::GridGenerator::hyper_cube(tria, left, right, colorize);
        }

        for(auto & cell : tria.active_cell_iterators())
          cell->set_material_id(0);

        if(global_refinements > 0)
          tria.refine_global(global_refinements);

        if(cfg.pre_refine_near_c0)
        {
          for(int step = 0; step < 2; ++step)
          {
            for(auto & cell : tria.active_cell_iterators())
            {
              if(cell->center().distance(mms.c0) < 0.45 and cell->level() < cfg.max_level)
              {
                cell->set_refine_flag();
              }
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

    if(cfg.curved_mesh)
    {
      std::shared_ptr<dealii::Mapping<dim>> linear_mapping;
      GridUtilities::create_mapping(linear_mapping, cfg.element_type, 1);

      curved_mapping_dof_vector =
        std::make_shared<MappingDoFVector<dim, Number>>(this->param.mapping_degree);
      CurvedDomainDisplacement<dim> disp_fn(0.05);
      curved_mapping_dof_vector->initialize_mapping_from_function(*linear_mapping,
                                                                  *grid.triangulation,
                                                                  disp_fn);

      mapping =
        std::const_pointer_cast<dealii::Mapping<dim>>(curved_mapping_dof_vector->get_mapping());
      multigrid_mappings =
        std::make_shared<MultigridMappings<dim, Number>>(curved_mapping_dof_vector,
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

  void
  set_boundary_descriptor() override
  {
    if(cfg.temporal_scheme == Structure::TemporalDiscretizationScheme::BDFConsistentSplitting)
    {
      auto const s = split_mms;
      for(dealii::types::boundary_id bid = 0; bid < 4; ++bid)
      {
        if(bid != 1)
        {
          this->boundary_descriptor->dirichlet_bc.emplace(
            bid,
            std::make_shared<VectorCallbackFunction<dim>>(
              [s](dealii::Point<dim> const & p, double const t) {
                dealii::Point<2> const p2(p[0], p[1]);
                auto const             val = s.u(p2, t);
                dealii::Tensor<1, dim> out;
                out[0] = val[0];
                out[1] = val[1];
                return out;
              }));
          auto acc_fn = std::make_shared<VectorCallbackFunction<dim>>(
            [s](dealii::Point<dim> const & p, double const t) {
              dealii::Point<2> const p2(p[0], p[1]);
              auto const             val = s.a(p2, t);
              dealii::Tensor<1, dim> out;
              out[0] = val[0];
              out[1] = val[1];
              return out;
            });
          this->boundary_descriptor->dirichlet_bc_initial_acceleration.emplace(bid, acc_fn);
          this->boundary_descriptor->dirichlet_bc_acceleration.emplace(bid, acc_fn);
          this->boundary_descriptor->dirichlet_bc_component_mask.emplace(
            bid, dealii::ComponentMask(dim, true));
        }
        else
        {
          this->boundary_descriptor->neumann_bc.emplace(
            bid,
            std::make_shared<VectorCallbackFunction<dim>>(
              [s](dealii::Point<dim> const & p, double const t) {
                dealii::Point<2> const  p2(p[0], p[1]);
                dealii::Tensor<1, 2>    N;
                N[0]       = 1.0;
                auto const val = s.traction(p2, N, t);
                dealii::Tensor<1, dim> out;
                out[0] = val[0];
                out[1] = val[1];
                return out;
              }));
        }
      }
    }
    else
    {
      auto const m = mms;
      this->boundary_descriptor->dirichlet_bc.emplace(
        0,
        std::make_shared<VectorCallbackFunction<dim>>(
          [m](dealii::Point<dim> const & p, double const t) { return m.u(p, t); }));
      this->boundary_descriptor->dirichlet_bc_initial_acceleration.emplace(
        0,
        std::make_shared<VectorCallbackFunction<dim>>(
          [m](dealii::Point<dim> const & p, double const t) { return m.a(p, t); }));
      this->boundary_descriptor->dirichlet_bc_component_mask.emplace(0, dealii::ComponentMask());
    }
  }

  void
  set_material_descriptor() override
  {
    if(cfg.temporal_scheme == Structure::TemporalDiscretizationScheme::BDFConsistentSplitting)
    {
      this->material_descriptor->emplace(
        0,
        std::make_shared<Structure::IncompressibleNeoHookeanData<dim>>(
          Structure::MaterialType::IncompressibleNeoHookean,
          split_mms.mu,
          100.0 /* bulk_modulus */,
          Structure::Type2D::PlaneStrain));
    }
    else
    {
      this->material_descriptor->emplace(
        0,
        std::make_shared<Structure::CompressibleNeoHookeanData<dim>>(
          Structure::MaterialType::CompressibleNeoHookean,
          mms.mu,
          mms.lambda,
          Structure::Type2D::PlaneStrain));
    }
  }

  void
  set_field_functions() override
  {
    if(cfg.temporal_scheme == Structure::TemporalDiscretizationScheme::BDFConsistentSplitting)
    {
      auto const s = split_mms;
      this->field_functions->right_hand_side = std::make_shared<VectorCallbackFunction<dim>>(
        [s](dealii::Point<dim> const & p, double const t) {
          dealii::Point<2> const p2(p[0], p[1]);
          auto const             val = s.body_force(p2, t);
          dealii::Tensor<1, dim> out;
          out[0] = val[0];
          out[1] = val[1];
          return out;
        });
      this->field_functions->initial_displacement = std::make_shared<VectorCallbackFunction<dim>>(
        [s](dealii::Point<dim> const & p, double const t) {
          dealii::Point<2> const p2(p[0], p[1]);
          auto const             val = s.u(p2, t);
          dealii::Tensor<1, dim> out;
          out[0] = val[0];
          out[1] = val[1];
          return out;
        });
      this->field_functions->initial_velocity = std::make_shared<VectorCallbackFunction<dim>>(
        [s](dealii::Point<dim> const & p, double const t) {
          dealii::Point<2> const p2(p[0], p[1]);
          auto const             val = s.v(p2, t);
          dealii::Tensor<1, dim> out;
          out[0] = val[0];
          out[1] = val[1];
          return out;
        });
      this->field_functions->initial_acceleration = std::make_shared<VectorCallbackFunction<dim>>(
        [s](dealii::Point<dim> const & p, double const t) {
          dealii::Point<2> const p2(p[0], p[1]);
          auto const             val = s.a(p2, t);
          dealii::Tensor<1, dim> out;
          out[0] = val[0];
          out[1] = val[1];
          return out;
        });
      this->field_functions->initial_pressure = std::make_shared<ScalarCallbackFunction<dim>>(
        [s](dealii::Point<dim> const & p, double const t) {
          dealii::Point<2> const p2(p[0], p[1]);
          return s.p(p2, t);
        });
    }
    else
    {
      auto const m                                = mms;
      this->field_functions->right_hand_side      = std::make_shared<VectorCallbackFunction<dim>>(
        [m](dealii::Point<dim> const & p, double const t) { return m.body_force(p, t); });
      this->field_functions->initial_displacement = std::make_shared<VectorCallbackFunction<dim>>(
        [m, this](dealii::Point<dim> const & p, double const t) {
          if(cfg.problem_type == Structure::ProblemType::Unsteady)
            return m.u(p, t);
          return dealii::Tensor<1, dim>();
        });
      this->field_functions->initial_velocity = std::make_shared<VectorCallbackFunction<dim>>(
        [m](dealii::Point<dim> const & p, double const t) { return m.v(p, t); });
      this->field_functions->initial_acceleration = std::make_shared<VectorCallbackFunction<dim>>(
        [m](dealii::Point<dim> const & p, double const t) { return m.a(p, t); });
    }
  }

  std::shared_ptr<Structure::PostProcessor<dim, Number>>
  create_postprocessor() override
  {
    std::shared_ptr<dealii::Function<dim>> exact_u;
    if(cfg.temporal_scheme == Structure::TemporalDiscretizationScheme::BDFConsistentSplitting)
    {
      auto const s = split_mms;
      exact_u      = std::make_shared<VectorCallbackFunction<dim>>(
        [s](dealii::Point<dim> const & p, double const t) {
          dealii::Point<2> const p2(p[0], p[1]);
          auto const             val = s.u(p2, t);
          dealii::Tensor<1, dim> out;
          out[0] = val[0];
          out[1] = val[1];
          return out;
        });
    }
    else
    {
      auto const m           = mms;
      bool const quasi_final = (cfg.problem_type == Structure::ProblemType::QuasiStatic);
      exact_u                = std::make_shared<VectorCallbackFunction<dim>>(
        [m, quasi_final](dealii::Point<dim> const & p, double const t) {
          return m.u(p, quasi_final ? 1.0 : t);
        });
    }

    double const probe_r = cfg.pre_refine_near_c0 ? 0.15 : 0.0;
    diag_pp = std::make_shared<DiagnosticPostProcessor<dim, Number>>(this->mpi_comm,
                                                                     exact_u,
                                                                     mms.c0,
                                                                     probe_r);
    return diag_pp;
  }

  StructureAMRConfig                         cfg;
  CompressibleNeoHookeanMMS<dim>             mms;
  IncompressibleConsistentSplittingMMS2D     split_mms;
  std::shared_ptr<MappingDoFVector<dim, Number>>      curved_mapping_dof_vector;
  std::shared_ptr<DiagnosticPostProcessor<dim, Number>> diag_pp;
};

std::shared_ptr<DiagnosticPostProcessor<2, double>>
run_case(StructureAMRConfig const & cfg, MPI_Comm const & comm)
{
  ScopedSilenceCout const silence;
  auto app    = std::make_shared<StructureAMRApplication<2, double>>(cfg, comm);
  auto driver = std::make_shared<Structure::Driver<2, double>>(comm, app, true, false);
  driver->setup();
  driver->solve();
  return app->get_diagnostics();
}

void
test_steady_amr_and_preconditioners(MPI_Comm const & comm)
{
  dealii::ConditionalOStream pcout(std::cout,
                                   dealii::Utilities::MPI::this_mpi_process(comm) == 0);

  // 1a. Distributed hypercubes with Multigrid + VertexPatch smoother (hanging nodes).
  {
    StructureAMRConfig cfg;
    cfg.problem_type        = Structure::ProblemType::Steady;
    cfg.triangulation_type  = TriangulationType::Distributed;
    cfg.element_type        = ElementType::Hypercube;
    cfg.degree              = 2;
    cfg.n_refine_global     = 2;
    cfg.preconditioner      = Structure::Preconditioner::Multigrid;
    cfg.mg_smoother_prec    = PreconditionerSmoother::VertexPatch;
    cfg.n_refinement_cycles = 2;
    cfg.max_level           = 5;
    cfg.min_level           = 1;
    cfg.frac_refine         = 0.30;
    cfg.frac_coarsen        = 0.05;

    auto const diag = run_case(cfg, comm);
    AssertThrow(diag->cycle_errors.size() == 3,
                dealii::ExcMessage("Expected 3 steady AMR solve cycles on hypercubes."));
    AssertThrow(diag->cycle_cells.back() > diag->cycle_cells.front(),
                dealii::ExcMessage("Expected cell count growth during steady hypercube AMR."));
    AssertThrow(diag->cycle_errors.front() / diag->cycle_errors.back() > 3.5,
                dealii::ExcMessage("Expected >3.5x L2 error reduction on steady hypercubes (got " +
                                   std::to_string(diag->cycle_errors.front()) + " -> " +
                                   std::to_string(diag->cycle_errors.back()) + ")."));
  }

  // Preconditioner coverage across hanging-node AMR rebuilds:
  // PointJacobi, AdditiveSchwarz, and AMG (when Trilinos or PETSc is available).
  std::vector<Structure::Preconditioner> precs = {Structure::Preconditioner::PointJacobi,
                                                  Structure::Preconditioner::AdditiveSchwarz};
#if defined(DEAL_II_WITH_TRILINOS) || defined(DEAL_II_WITH_PETSC)
  precs.push_back(Structure::Preconditioner::AMG);
#endif
  for(auto const prec : precs)
  {
    StructureAMRConfig cfg;
    cfg.problem_type        = Structure::ProblemType::Steady;
    cfg.triangulation_type  = TriangulationType::Distributed;
    cfg.element_type        = ElementType::Hypercube;
    cfg.degree              = 2;
    cfg.n_refine_global     = 2;
    cfg.preconditioner      = prec;
    cfg.n_refinement_cycles = 1;
    cfg.max_level           = 4;
    cfg.min_level           = 1;
    cfg.frac_refine         = 0.30;
    cfg.frac_coarsen        = 0.05;

    auto const diag = run_case(cfg, comm);
    AssertThrow(diag->n_amr_rebuilds == 1 and
                  diag->cycle_errors.back() < 0.6 * diag->cycle_errors.front(),
                dealii::ExcMessage("Preconditioner rebuild check failed in steady structure AMR."));
  }

  // 1b. FullyDistributed simplices with h-Multigrid across 2 MPI ranks.
  {
    StructureAMRConfig cfg;
    cfg.problem_type        = Structure::ProblemType::Steady;
    cfg.triangulation_type  = TriangulationType::FullyDistributed;
    cfg.element_type        = ElementType::Simplex;
    cfg.degree              = 2;
    cfg.n_refine_global     = 1;
    cfg.preconditioner      = Structure::Preconditioner::Multigrid;
    cfg.mg_smoother_prec    = PreconditionerSmoother::PointJacobi;
    cfg.n_refinement_cycles = 2;
    cfg.max_level           = 4;
    cfg.min_level           = 0;
    cfg.frac_refine         = 0.30;
    cfg.frac_coarsen        = 0.05;

    auto const diag = run_case(cfg, comm);
    AssertThrow(diag->cycle_errors.size() == 3,
                dealii::ExcMessage("Expected 3 steady AMR solve cycles on simplices."));
    AssertThrow(diag->cycle_cells.back() > diag->cycle_cells.front(),
                dealii::ExcMessage("Expected cell count growth during steady simplex AMR."));
    AssertThrow(diag->cycle_errors.front() / diag->cycle_errors.back() > 3.0,
                dealii::ExcMessage("Expected >3.0x L2 error reduction on steady simplices (got " +
                                   std::to_string(diag->cycle_errors.front()) + " -> " +
                                   std::to_string(diag->cycle_errors.back()) + ")."));
  }

  pcout << "Steady structure AMR (hypercube + simplex + preconditioners): OK" << std::endl;
}

void
test_quasi_static_amr(MPI_Comm const & comm)
{
  dealii::ConditionalOStream pcout(std::cout,
                                   dealii::Utilities::MPI::this_mpi_process(comm) == 0);

  StructureAMRConfig coarse_cfg;
  coarse_cfg.problem_type      = Structure::ProblemType::QuasiStatic;
  coarse_cfg.enable_adaptivity = false;
  coarse_cfg.n_refine_global   = 2;
  coarse_cfg.load_increment    = 0.5;
  auto const coarse_diag       = run_case(coarse_cfg, comm);

  StructureAMRConfig amr_cfg   = coarse_cfg;
  amr_cfg.enable_adaptivity    = true;
  amr_cfg.trigger_every_n      = 1;
  amr_cfg.max_level            = 4;
  amr_cfg.min_level            = 1;
  amr_cfg.frac_refine          = 0.30;
  amr_cfg.frac_coarsen         = 0.05;
  auto const amr_diag          = run_case(amr_cfg, comm);

  AssertThrow(amr_diag->n_amr_rebuilds >= 2 and
                amr_diag->cycle_cells.back() > coarse_diag->cycle_cells.back(),
              dealii::ExcMessage("Expected load-step mesh adaptation in quasi-static structure."));
  AssertThrow(amr_diag->cycle_errors.back() < 0.45 * coarse_diag->cycle_errors.back(),
              dealii::ExcMessage("Expected quasi-static AMR to reduce final L2 error vs coarse "
                                 "mesh (got " +
                                 std::to_string(amr_diag->cycle_errors.back()) + " vs " +
                                 std::to_string(coarse_diag->cycle_errors.back()) + ")."));

  pcout << "Quasi-static structure AMR: OK" << std::endl;
}

void
test_unsteady_curved_simplex_coarsening_and_restart(MPI_Comm const & comm)
{
  dealii::ConditionalOStream pcout(std::cout,
                                   dealii::Utilities::MPI::this_mpi_process(comm) == 0);

  std::string const tmp_dir =
    (std::filesystem::temp_directory_path() / "exadg_amr_structure_restart").string() + "/";
  if(dealii::Utilities::MPI::this_mpi_process(comm) == 0)
  {
    std::filesystem::remove_all(tmp_dir);
    std::filesystem::create_directories(tmp_dir);
  }
  MPI_Barrier(comm);

  // Uniform coarse reference on curved FullyDistributed simplices.
  StructureAMRConfig base_cfg;
  base_cfg.problem_type       = Structure::ProblemType::Unsteady;
  base_cfg.triangulation_type = TriangulationType::FullyDistributed;
  base_cfg.element_type       = ElementType::Simplex;
  base_cfg.degree             = 2;
  base_cfg.n_refine_global    = 1;
  base_cfg.curved_mesh        = true;
  base_cfg.preconditioner     = Structure::Preconditioner::PointJacobi;
  base_cfg.start_time         = 0.0;
  base_cfg.end_time           = 0.36;
  base_cfg.dt                 = 0.015;
  base_cfg.enable_adaptivity  = false;
  auto const uniform_diag     = run_case(base_cfg, comm);

  // Full uninterrupted AMR run with pre-refined wake near c0 so wake coarsens
  // while the translating pulse front refines; writes restart mid-run.
  StructureAMRConfig full_cfg     = base_cfg;
  full_cfg.enable_adaptivity      = true;
  full_cfg.pre_refine_near_c0     = true;
  full_cfg.trigger_every_n        = 3;
  full_cfg.min_level              = 1;
  full_cfg.max_level              = 3;
  full_cfg.frac_refine            = 0.25;
  full_cfg.frac_coarsen           = 0.45;
  full_cfg.write_restart          = true;
  full_cfg.restart_dir            = tmp_dir;
  full_cfg.restart_file           = "gen_alpha";
  full_cfg.restart_interval_steps = 11;
  auto const full_diag            = run_case(full_cfg, comm);

  AssertThrow(not full_diag->c0_region_max_levels.empty() and
                full_diag->c0_region_max_levels.back() < full_diag->c0_region_max_levels.front(),
              dealii::ExcMessage("Expected wake coarsening on curved FullyDistributed simplices (" +
                                 std::to_string(full_diag->c0_region_max_levels.front()) + " -> " +
                                 std::to_string(full_diag->c0_region_max_levels.back()) + ")."));
  AssertThrow(full_diag->cycle_errors.back() < 0.72 * uniform_diag->cycle_errors.back(),
              dealii::ExcMessage("Expected unsteady simplex AMR L2 error improvement over uniform "
                                 "level-1 mesh (got " +
                                 std::to_string(full_diag->cycle_errors.back()) + " vs " +
                                 std::to_string(uniform_diag->cycle_errors.back()) + ")."));

  // Resume from mid-simulation checkpoint onto adapted curved FullyDistributed simplex mesh.
  StructureAMRConfig part2_cfg = full_cfg;
  part2_cfg.write_restart      = false;
  part2_cfg.read_restart       = true;
  auto const restart_diag      = run_case(part2_cfg, comm);

  AssertThrow(restart_diag->cycle_cells.back() == full_diag->cycle_cells.back() and
                restart_diag->cycle_dofs.back() == full_diag->cycle_dofs.back(),
              dealii::ExcMessage("Mismatch in cell/DoF count after curved simplex structure AMR "
                                 "restart."));
  double const rel_diff = std::abs(restart_diag->cycle_errors.back() - full_diag->cycle_errors.back()) /
                          std::max(1.e-15, full_diag->cycle_errors.back());
  AssertThrow(rel_diff < 1.e-6,
              dealii::ExcMessage("Mismatch in final L2 error after curved simplex structure AMR "
                                 "restart."));

  MPI_Barrier(comm);
  if(dealii::Utilities::MPI::this_mpi_process(comm) == 0)
    std::filesystem::remove_all(tmp_dir);

  pcout << "Unsteady GeneralizedAlpha curved simplex AMR + coarsening + restart: OK" << std::endl;
}

void
test_consistent_splitting_amr_and_restart(MPI_Comm const & comm)
{
  dealii::ConditionalOStream pcout(std::cout,
                                   dealii::Utilities::MPI::this_mpi_process(comm) == 0);

  std::string const tmp_dir =
    (std::filesystem::temp_directory_path() / "exadg_amr_structure_splitting_restart").string() + "/";
  if(dealii::Utilities::MPI::this_mpi_process(comm) == 0)
  {
    std::filesystem::remove_all(tmp_dir);
    std::filesystem::create_directories(tmp_dir);
  }
  MPI_Barrier(comm);

  StructureAMRConfig coarse_cfg;
  coarse_cfg.problem_type = Structure::ProblemType::Unsteady;
  coarse_cfg.temporal_scheme =
    Structure::TemporalDiscretizationScheme::BDFConsistentSplitting;
  coarse_cfg.triangulation_type = TriangulationType::Distributed;
  coarse_cfg.element_type       = ElementType::Hypercube;
  coarse_cfg.degree             = 2;
  coarse_cfg.n_refine_global    = 2;
  coarse_cfg.preconditioner     = Structure::Preconditioner::PointJacobi;
  coarse_cfg.start_time         = 0.0;
  coarse_cfg.end_time           = 0.04;
  coarse_cfg.dt                 = 0.005;
  coarse_cfg.enable_adaptivity  = false;
  auto const coarse_diag        = run_case(coarse_cfg, comm);

  StructureAMRConfig full_cfg     = coarse_cfg;
  full_cfg.enable_adaptivity      = true;
  full_cfg.trigger_every_n        = 2;
  full_cfg.min_level              = 2;
  full_cfg.max_level              = 4;
  full_cfg.frac_refine            = 0.25;
  full_cfg.frac_coarsen           = 0.05;
  full_cfg.write_restart          = true;
  full_cfg.restart_dir            = tmp_dir;
  full_cfg.restart_file           = "splitting";
  full_cfg.restart_interval_steps = 5;
  auto const full_diag            = run_case(full_cfg, comm);

  AssertThrow(full_diag->n_amr_rebuilds >= 2 and
                full_diag->cycle_cells.back() > coarse_diag->cycle_cells.back(),
              dealii::ExcMessage("Expected mesh adaptation in BDFConsistentSplitting AMR."));
  AssertThrow(full_diag->cycle_errors.back() < 0.65 * coarse_diag->cycle_errors.back(),
              dealii::ExcMessage("Expected BDFConsistentSplitting AMR L2 error improvement over "
                                 "coarse mesh (got " +
                                 std::to_string(full_diag->cycle_errors.back()) + " vs " +
                                 std::to_string(coarse_diag->cycle_errors.back()) + ")."));

  // Restart verification across adapted consistent-splitting (u, p) state.
  StructureAMRConfig part2_cfg = full_cfg;
  part2_cfg.write_restart      = false;
  part2_cfg.read_restart       = true;
  auto const restart_diag      = run_case(part2_cfg, comm);

  AssertThrow(restart_diag->cycle_cells.back() == full_diag->cycle_cells.back() and
                restart_diag->cycle_dofs.back() == full_diag->cycle_dofs.back(),
              dealii::ExcMessage("Mismatch in cell/DoF count after BDFConsistentSplitting AMR "
                                 "restart."));
  double const rel_diff = std::abs(restart_diag->cycle_errors.back() - full_diag->cycle_errors.back()) /
                          std::max(1.e-15, full_diag->cycle_errors.back());
  AssertThrow(rel_diff < 1.e-6,
              dealii::ExcMessage("Mismatch in final L2 error after BDFConsistentSplitting AMR "
                                 "restart."));

  MPI_Barrier(comm);
  if(dealii::Utilities::MPI::this_mpi_process(comm) == 0)
    std::filesystem::remove_all(tmp_dir);

  pcout << "Unsteady BDFConsistentSplitting AMR + multi-field estimator + restart: OK"
        << std::endl;
}

} // namespace

int
main(int argc, char ** argv)
{
  try
  {
    dealii::Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);
    MPI_Comm const                           comm = MPI_COMM_WORLD;

    test_steady_amr_and_preconditioners(comm);
    test_quasi_static_amr(comm);
    test_unsteady_curved_simplex_coarsening_and_restart(comm);
    test_consistent_splitting_amr_and_restart(comm);
  }
  catch(std::exception & exc)
  {
    std::cerr << std::endl
              << std::endl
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
              << std::endl
              << "----------------------------------------------------" << std::endl
              << "Unknown exception!" << std::endl
              << "Aborting!" << std::endl
              << "----------------------------------------------------" << std::endl;
    return 1;
  }

  return 0;
}
