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
 * Verifies the matrix-free BDF consistent splitting solver for incompressible
 * finite-strain Neo-Hookean hyperelasticity (OperatorConsistentSplitting,
 * TimeIntBDFConsistentSplitting, and Driver integration):
 *   1. 2D BDF1 and BDF2 temporal convergence on finite-strain isochoric stretch
 *      with mixed displacement/traction BCs (implicit and extrapolated
 *      cofactors), verifying boundary pressure L^infty convergence and J = 1.
 *   2. 2D spatial convergence on a manufactured nonlinear isochoric motion for
 *      equal-order Q_1/Q_1 and Q_2/Q_2 as well as mixed-order Q_2/Q_1 spaces.
 *   3. 2D traction-free rotating disk verifying centripetal pressure curvature
 *      from the geometric cofactor rate H_dot : Grad V and volume preservation.
 *   4. 3D mixed-BC and pure-Dirichlet (singular pressure) verification, single
 *      precision instantiation, and end-to-end Structure::Driver execution.
 *   8. Spatial convergence and 3D verification on meshes with several types of
 *      cells.
 *   9. Multigrid on simplex and mixed meshes.
 */

// C/C++
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>

// deal.II
#include <deal.II/base/conditional_ostream.h>
#include <deal.II/base/function.h>
#include <deal.II/base/mpi.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/manifold_lib.h>

// ExaDG
#include <exadg/grid/grid_utilities.h>
#include <exadg/grid/hyper_rectangle.h>
#include <exadg/structure/driver.h>
#include <exadg/structure/material/library/incompressible_neo_hookean.h>
#include <exadg/structure/spatial_discretization/operator_consistent_splitting.h>
#include <exadg/structure/time_integration/time_int_bdf_consistent_splitting.h>

namespace ExaDG
{
namespace
{
template<int dim>
struct AnalyticalStretch
{
  double mu    = 4.0;
  double rho0  = 1.0;
  double amp   = 0.30;
  double omega = 1.5;

  void
  s_vals(double const t, double & s, double & ds, double & dds) const
  {
    s   = amp * std::sin(omega * t);
    ds  = amp * omega * std::cos(omega * t);
    dds = -amp * omega * omega * std::sin(omega * t);
  }

  dealii::Tensor<1, dim>
  u(dealii::Point<dim> const & X, double const t) const
  {
    double s, ds, dds;
    s_vals(t, s, ds, dds);
    dealii::Tensor<1, dim> res;
    if constexpr(dim == 2)
    {
      res[0] = (std::exp(s) - 1.0) * X[0];
      res[1] = (std::exp(-s) - 1.0) * X[1];
    }
    else
    {
      res[0] = (std::exp(s) - 1.0) * X[0];
      res[1] = (std::exp(-0.5 * s) - 1.0) * X[1];
      res[2] = (std::exp(-0.5 * s) - 1.0) * X[2];
    }
    return res;
  }

  dealii::Tensor<1, dim>
  v(dealii::Point<dim> const & X, double const t) const
  {
    double s, ds, dds;
    s_vals(t, s, ds, dds);
    dealii::Tensor<1, dim> res;
    if constexpr(dim == 2)
    {
      res[0] = ds * std::exp(s) * X[0];
      res[1] = -ds * std::exp(-s) * X[1];
    }
    else
    {
      res[0] = ds * std::exp(s) * X[0];
      res[1] = -0.5 * ds * std::exp(-0.5 * s) * X[1];
      res[2] = -0.5 * ds * std::exp(-0.5 * s) * X[2];
    }
    return res;
  }

  dealii::Tensor<1, dim>
  a(dealii::Point<dim> const & X, double const t) const
  {
    double s, ds, dds;
    s_vals(t, s, ds, dds);
    dealii::Tensor<1, dim> res;
    if constexpr(dim == 2)
    {
      res[0] = (dds + ds * ds) * std::exp(s) * X[0];
      res[1] = (-dds + ds * ds) * std::exp(-s) * X[1];
    }
    else
    {
      res[0] = (dds + ds * ds) * std::exp(s) * X[0];
      res[1] = (-0.5 * dds + 0.25 * ds * ds) * std::exp(-0.5 * s) * X[1];
      res[2] = (-0.5 * dds + 0.25 * ds * ds) * std::exp(-0.5 * s) * X[2];
    }
    return res;
  }

  double
  p(dealii::Point<dim> const & X, double const t) const
  {
    double s, ds, dds;
    s_vals(t, s, ds, dds);
    if constexpr(dim == 2)
    {
      return mu - 0.5 * rho0 *
                    ((dds + ds * ds) * std::exp(2.0 * s) * X[0] * X[0] +
                     (-dds + ds * ds) * std::exp(-2.0 * s) * X[1] * X[1]);
    }
    else
    {
      return mu - 0.5 * rho0 *
                    ((dds + ds * ds) * std::exp(2.0 * s) * X[0] * X[0] +
                     (-0.5 * dds + 0.25 * ds * ds) * std::exp(-s) * (X[1] * X[1] + X[2] * X[2]));
    }
  }

  dealii::Tensor<1, dim>
  traction(dealii::Point<dim> const & X, dealii::Tensor<1, dim> const & N, double const t) const
  {
    double s, ds, dds;
    s_vals(t, s, ds, dds);
    dealii::Tensor<2, dim> F;
    if constexpr(dim == 2)
    {
      F[0][0] = std::exp(s);
      F[1][1] = std::exp(-s);
    }
    else
    {
      F[0][0] = std::exp(s);
      F[1][1] = std::exp(-0.5 * s);
      F[2][2] = std::exp(-0.5 * s);
    }
    dealii::Tensor<2, dim> const H = Structure::compute_cofactor<dim, double>(F);
    return (mu * F - p(X, t) * H) * N;
  }
};

struct AnalyticalMMS2D
{
  double mu    = 4.0;
  double rho0  = 1.0;
  double amp   = 0.10;
  double omega = 2.0;

  void
  A_vals(double const t, double & A, double & dA, double & ddA) const
  {
    A   = amp * std::sin(omega * t);
    dA  = amp * omega * std::cos(omega * t);
    ddA = -amp * omega * omega * std::sin(omega * t);
  }

  dealii::Tensor<1, 2>
  u(dealii::Point<2> const & X, double const t) const
  {
    double A, dA, ddA;
    A_vals(t, A, dA, ddA);
    double const         pi  = dealii::numbers::PI;
    double const         xi1 = X[0] + A * std::sin(pi * X[1]);
    double const         xi2 = X[1] + A * std::sin(pi * xi1);
    dealii::Tensor<1, 2> res;
    res[0] = xi1 - X[0];
    res[1] = xi2 - X[1];
    return res;
  }

  dealii::Tensor<1, 2>
  v(dealii::Point<2> const & X, double const t) const
  {
    double A, dA, ddA;
    A_vals(t, A, dA, ddA);
    double const         pi   = dealii::numbers::PI;
    double const         sX2  = std::sin(pi * X[1]);
    double const         xi1  = X[0] + A * sX2;
    double const         dxi1 = dA * sX2;
    dealii::Tensor<1, 2> res;
    res[0] = dxi1;
    res[1] = dA * std::sin(pi * xi1) + A * pi * std::cos(pi * xi1) * dxi1;
    return res;
  }

  dealii::Tensor<1, 2>
  a(dealii::Point<2> const & X, double const t) const
  {
    double A, dA, ddA;
    A_vals(t, A, dA, ddA);
    double const         pi    = dealii::numbers::PI;
    double const         sX2   = std::sin(pi * X[1]);
    double const         xi1   = X[0] + A * sX2;
    double const         dxi1  = dA * sX2;
    double const         ddxi1 = ddA * sX2;
    double const         sxi1  = std::sin(pi * xi1);
    double const         cxi1  = std::cos(pi * xi1);
    dealii::Tensor<1, 2> res;
    res[0] = ddxi1;
    res[1] = ddA * sxi1 + 2.0 * dA * pi * cxi1 * dxi1 +
             A * (-pi * pi * sxi1 * dxi1 * dxi1 + pi * cxi1 * ddxi1);
    return res;
  }

  dealii::Tensor<2, 2>
  F(dealii::Point<2> const & X, double const t) const
  {
    double A, dA, ddA;
    A_vals(t, A, dA, ddA);
    double const         pi  = dealii::numbers::PI;
    double const         xi1 = X[0] + A * std::sin(pi * X[1]);
    double const         g1  = pi * A * std::cos(pi * X[1]);
    double const         g2  = pi * A * std::cos(pi * xi1);
    dealii::Tensor<2, 2> res;
    res[0][0] = 1.0;
    res[0][1] = g1;
    res[1][0] = g2;
    res[1][1] = 1.0 + g1 * g2;
    return res;
  }

  double
  p(dealii::Point<2> const & X, double const t) const
  {
    double const pi = dealii::numbers::PI;
    return mu + 0.5 * mu * std::cos(pi * X[0]) * std::cos(pi * X[1]) * std::cos(omega * t);
  }

  dealii::Tensor<1, 2>
  f0(dealii::Point<2> const & X, double const t) const
  {
    double A, dA, ddA;
    A_vals(t, A, dA, ddA);
    double const pi   = dealii::numbers::PI;
    double const sX2  = std::sin(pi * X[1]);
    double const cX2  = std::cos(pi * X[1]);
    double const xi1  = X[0] + A * sX2;
    double const sxi1 = std::sin(pi * xi1);
    double const cxi1 = std::cos(pi * xi1);

    double const xi1_y  = pi * A * cX2;
    double const xi1_yy = -pi * pi * A * sX2;
    double const xi2_xx = -A * pi * pi * sxi1;
    double const xi2_yy = A * (-pi * pi * sxi1 * xi1_y * xi1_y + pi * cxi1 * xi1_yy);

    dealii::Tensor<1, 2> lap_u;
    lap_u[0] = xi1_yy;
    lap_u[1] = xi2_xx + xi2_yy;

    double const         ct = 0.5 * mu * std::cos(omega * t);
    dealii::Tensor<1, 2> gp;
    gp[0] = -pi * ct * std::sin(pi * X[0]) * std::cos(pi * X[1]);
    gp[1] = -pi * ct * std::cos(pi * X[0]) * std::sin(pi * X[1]);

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

template<int dim, typename Fn>
class VectorLambdaFunction : public dealii::Function<dim>
{
public:
  explicit VectorLambdaFunction(Fn fn_in) : dealii::Function<dim>(dim), fn(fn_in)
  {
  }

  double
  value(dealii::Point<dim> const & pt, unsigned int const c) const override
  {
    return fn(pt, this->get_time())[c];
  }

private:
  Fn fn;
};

template<int dim, typename Fn>
class ScalarLambdaFunction : public dealii::Function<dim>
{
public:
  explicit ScalarLambdaFunction(Fn fn_in) : dealii::Function<dim>(1), fn(fn_in)
  {
  }

  double
  value(dealii::Point<dim> const & pt, unsigned int const) const override
  {
    return fn(pt, this->get_time());
  }

private:
  Fn fn;
};

struct SplitErrors
{
  // average Newton, linear momentum, and PPE iterations per time step
  std::array<double, 3> iterations = {{0.0, 0.0, 0.0}};

  double err_u    = 0.0;
  double err_v    = 0.0;
  double err_p    = 0.0;
  double err_p_b  = 0.0;
  double err_J    = 0.0;
  double err_divV = 0.0;
};

// Creates the unit cube with a single cell for hypercubes and two cells per
// direction otherwise, where four layers contain all types of cells in 3d.
template<int dim>
void
create_unit_cube(dealii::Triangulation<dim> & tria, ElementType const element_type)
{
  if(element_type == ElementType::Hypercube)
  {
    dealii::GridGenerator::hyper_cube(tria, 0.0, 1.0, true /* colorize */);
  }
  else
  {
    dealii::Point<dim> p1, p2;
    for(unsigned int d = 0; d < dim; ++d)
      p2[d] = 1.0;
    std::vector<unsigned int> repetitions(dim, 2);
    if(dim == 3)
      repetitions[dim - 1] = 4;
    create_subdivided_hyper_rectangle(tria, repetitions, p1, p2, element_type, true);
  }
}

template<int dim, typename Number = double>
SplitErrors
run_stretch_case(MPI_Comm const &             mpi_comm,
                 unsigned int const           deg_u,
                 Structure::PressureDegree    p_deg,
                 unsigned int const           n_ref,
                 unsigned int const           bdf_order,
                 double const                 dt,
                 double const                 t_end,
                 Structure::CofactorTreatment cof_mode,
                 bool const                   all_dirichlet,
                 Structure::Preconditioner preconditioner = Structure::Preconditioner::PointJacobi,
                 MultigridType             mg_type        = MultigridType::hpMG,
                 bool                      fixed_c0_bdf1  = true,
                 ElementType               element_type   = ElementType::Hypercube)
{
  std::ostringstream sink;
  auto * const       old_buf = std::cout.rdbuf(sink.rdbuf());

  AnalyticalStretch<dim> exact;

  Structure::Parameters param;
  param.problem_type             = Structure::ProblemType::Unsteady;
  param.large_deformation        = true;
  param.body_force               = false;
  param.density                  = exact.rho0;
  param.start_time               = 0.0;
  param.end_time                 = t_end;
  param.time_step_size           = dt;
  param.temporal_discretization  = Structure::TemporalDiscretizationScheme::BDFConsistentSplitting;
  param.bdf_order                = bdf_order;
  param.bdf_start_with_low_order = false;
  param.grid.triangulation_type  = element_type == ElementType::Hypercube ?
                                     TriangulationType::Distributed :
                                     TriangulationType::FullyDistributed;
  param.grid.element_type        = element_type;
  param.grid.n_refine_global     = n_ref;
  param.degree                   = deg_u;
  // required for h-multigrid
  param.grid.create_coarse_triangulations = element_type != ElementType::Hypercube;
  param.mapping_degree                    = 1;
  param.pressure_degree                   = p_deg;
  param.splitting_cofactor_treatment      = cof_mode;
  param.splitting_leray_factor            = (bdf_order == 1) ? 1.0 : 0.75;
  param.splitting_volume_penalty_factor   = (bdf_order == 1) ? 0.5 : 0.25;
  // The first-order check uses a fixed c0: with the capped default
  // (c0 min(1, (dt/dt_*)^2)) BDF1 p is pre-asymptotic on dt = 0.02, 0.01; the
  // shipped capped configuration is checked separately.
  if(bdf_order == 1 and fixed_c0_bdf1)
    param.splitting_volume_penalty_crossover_time_step = 0.0;
  param.splitting_augmented_lagrangian_factor = 2.0;
  if constexpr(std::is_same_v<Number, float>)
  {
    param.newton_solver_data   = Newton::SolverData(25, 5.e-5, 1.e-4);
    param.solver_data          = SolverData(1000, 1.e-6, 1.e-4, LinearSolver::GMRES, 50);
    param.pressure_solver_data = SolverData(1000, 1.e-6, 1.e-4, LinearSolver::CG, 50);
  }
  else
  {
    param.newton_solver_data = Newton::SolverData(25, 1.e-11, 1.e-9);
    param.solver_data =
      SolverData(1000,
                 1.e-12,
                 1.e-9,
                 cof_mode == Structure::CofactorTreatment::Extrapolated ? LinearSolver::CG :
                                                                          LinearSolver::GMRES,
                 50);
    param.pressure_solver_data = SolverData(1000, 1.e-12, 1.e-9, LinearSolver::CG, 50);
  }
  param.preconditioner               = preconditioner;
  param.pressure_preconditioner      = preconditioner;
  param.multigrid_data.type          = mg_type;
  param.pressure_multigrid_data.type = mg_type;
  param.update_preconditioner        = true;
  param.mapping_degree_coarse_grids  = 1;
  param.check();

  auto grid        = std::make_shared<Grid<dim>>();
  auto create_tria = [&](dealii::Triangulation<dim> &                             tria,
                         std::vector<dealii::GridTools::PeriodicFacePair<
                           typename dealii::Triangulation<dim>::cell_iterator>> & periodic_faces,
                         unsigned int const                                       global_ref,
                         std::vector<unsigned int> const &                        local_ref) {
    (void)periodic_faces;
    (void)local_ref;
    create_unit_cube(tria, element_type);
    for(auto & cell : tria.active_cell_iterators())
      cell->set_material_id(0);
    if(global_ref > 0)
      tria.refine_global(global_ref);
  };

  std::shared_ptr<dealii::Mapping<dim>>           mapping;
  std::shared_ptr<MultigridMappings<dim, Number>> mg_mappings;
  GridUtilities::create_triangulation_with_multigrid<dim>(
    *grid, mpi_comm, param.grid, param.involves_h_multigrid(), create_tria, {});
  GridUtilities::create_mapping_with_multigrid(mapping,
                                               mg_mappings,
                                               param.grid.element_type,
                                               param.mapping_degree,
                                               param.mapping_degree_coarse_grids,
                                               param.involves_h_multigrid());

  auto make_u_fn = [exact]() {
    return std::make_shared<VectorLambdaFunction<
      dim,
      std::function<dealii::Tensor<1, dim>(dealii::Point<dim> const &, double)>>>(
      [exact](dealii::Point<dim> const & X, double t) { return exact.u(X, t); });
  };
  auto make_v_fn = [exact]() {
    return std::make_shared<VectorLambdaFunction<
      dim,
      std::function<dealii::Tensor<1, dim>(dealii::Point<dim> const &, double)>>>(
      [exact](dealii::Point<dim> const & X, double t) { return exact.v(X, t); });
  };
  auto make_a_fn = [exact]() {
    return std::make_shared<VectorLambdaFunction<
      dim,
      std::function<dealii::Tensor<1, dim>(dealii::Point<dim> const &, double)>>>(
      [exact](dealii::Point<dim> const & X, double t) { return exact.a(X, t); });
  };
  auto make_p_fn = [exact]() {
    return std::make_shared<
      ScalarLambdaFunction<dim, std::function<double(dealii::Point<dim> const &, double)>>>(
      [exact](dealii::Point<dim> const & X, double t) { return exact.p(X, t); });
  };

  auto u_fn = make_u_fn();
  auto v_fn = make_v_fn();
  auto p_fn = make_p_fn();

  auto bc = std::make_shared<Structure::BoundaryDescriptor<dim>>();
  for(dealii::types::boundary_id bid = 0; bid < 2 * dim; ++bid)
  {
    if(all_dirichlet or (bid % 2 == 0))
    {
      bc->dirichlet_bc.emplace(bid, make_u_fn());
      bc->dirichlet_bc_initial_acceleration.emplace(bid, make_a_fn());
      bc->dirichlet_bc_acceleration.emplace(bid, make_a_fn());
      bc->dirichlet_bc_component_mask.emplace(bid, dealii::ComponentMask(dim, true));
    }
    else
    {
      dealii::Tensor<1, dim> N;
      N[bid / 2] = 1.0;
      auto tr_fn = std::make_shared<VectorLambdaFunction<
        dim,
        std::function<dealii::Tensor<1, dim>(dealii::Point<dim> const &, double)>>>(
        [exact, N](dealii::Point<dim> const & X, double t) { return exact.traction(X, N, t); });
      bc->neumann_bc.emplace(bid, tr_fn);
    }
  }

  auto ff                  = std::make_shared<Structure::FieldFunctions<dim>>();
  ff->right_hand_side      = std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim);
  ff->initial_displacement = u_fn;
  ff->initial_velocity     = v_fn;
  ff->initial_pressure     = p_fn;

  auto md = std::make_shared<Structure::MaterialDescriptor>();
  md->emplace(0,
              std::make_shared<Structure::IncompressibleNeoHookeanData<dim>>(
                Structure::MaterialType::IncompressibleNeoHookean,
                exact.mu,
                0.0 /* bulk_modulus */,
                Structure::Type2D::PlaneStrain));

  auto split_op = std::make_shared<Structure::OperatorConsistentSplitting<dim, Number>>(
    grid, mapping, bc, ff, md, param, mpi_comm, mg_mappings);
  split_op->setup();

  Structure::TimeIntBDFConsistentSplitting<dim, Number> ti(
    split_op, nullptr, nullptr, param, mpi_comm, true /* is_test */);
  ti.setup(false);
  ti.timeloop();

  SplitErrors out;
  out.iterations = ti.get_average_iterations();
  double linf_J = 0.0, linf_p = 0.0;
  out.err_u = split_op->compute_displacement_l2_error(ti.get_displacement(), *u_fn, t_end);
  out.err_v = split_op->compute_velocity_l2_error(ti.get_velocity(), *v_fn, t_end);
  split_op->compute_pressure_errors(
    ti.get_pressure(), *p_fn, t_end, true, out.err_p, linf_p, out.err_p_b);
  split_op->compute_volume_error_norms(ti.get_displacement(), out.err_J, linf_J);
  out.err_divV =
    split_op->compute_velocity_divergence_l2_norm(ti.get_displacement(), ti.get_velocity());

  std::cout.rdbuf(old_buf);
  return out;
}

SplitErrors
run_mms_2d(MPI_Comm const &          mpi_comm,
           unsigned int const        deg_u,
           Structure::PressureDegree p_deg,
           unsigned int const        n_ref,
           ElementType const         element_type = ElementType::Hypercube)
{
  std::ostringstream sink;
  auto * const       old_buf = std::cout.rdbuf(sink.rdbuf());

  AnalyticalMMS2D exact;
  double const    dt    = 0.0025;
  double const    t_end = 0.05;

  Structure::Parameters param;
  param.problem_type             = Structure::ProblemType::Unsteady;
  param.large_deformation        = true;
  param.body_force               = true;
  param.density                  = exact.rho0;
  param.start_time               = 0.0;
  param.end_time                 = t_end;
  param.time_step_size           = dt;
  param.temporal_discretization  = Structure::TemporalDiscretizationScheme::BDFConsistentSplitting;
  param.bdf_order                = 2;
  param.bdf_start_with_low_order = false;
  param.grid.triangulation_type  = element_type == ElementType::Hypercube ?
                                     TriangulationType::Distributed :
                                     TriangulationType::FullyDistributed;
  param.grid.element_type        = element_type;
  param.grid.n_refine_global     = n_ref;
  param.degree                   = deg_u;
  param.mapping_degree           = 1;
  param.pressure_degree          = p_deg;
  param.splitting_leray_factor   = 0.75;
  param.splitting_volume_penalty_factor       = 0.25;
  param.splitting_augmented_lagrangian_factor = 2.0;
  param.newton_solver_data                    = Newton::SolverData(25, 1.e-11, 1.e-9);
  param.solver_data             = SolverData(1000, 1.e-12, 1.e-9, LinearSolver::GMRES, 50);
  param.preconditioner          = Structure::Preconditioner::PointJacobi;
  param.pressure_solver_data    = SolverData(1000, 1.e-12, 1.e-9, LinearSolver::CG, 50);
  param.preconditioner          = Structure::Preconditioner::PointJacobi;
  param.pressure_preconditioner = Structure::Preconditioner::PointJacobi;
  param.check();

  auto grid        = std::make_shared<Grid<2>>();
  auto create_tria = [&](dealii::Triangulation<2> &                             tria,
                         std::vector<dealii::GridTools::PeriodicFacePair<
                           typename dealii::Triangulation<2>::cell_iterator>> & periodic_faces,
                         unsigned int const                                     global_ref,
                         std::vector<unsigned int> const &                      local_ref) {
    (void)periodic_faces;
    (void)local_ref;
    create_unit_cube(tria, element_type);
    for(auto & cell : tria.active_cell_iterators())
      cell->set_material_id(0);
    if(global_ref > 0)
      tria.refine_global(global_ref);
  };

  std::shared_ptr<dealii::Mapping<2>>           mapping;
  std::shared_ptr<MultigridMappings<2, double>> mg_mappings;
  GridUtilities::create_triangulation_with_multigrid<2>(
    *grid, mpi_comm, param.grid, false, create_tria, {});
  GridUtilities::create_mapping_with_multigrid(
    mapping, mg_mappings, param.grid.element_type, param.mapping_degree, 1, false);

  auto u_fn = std::make_shared<
    VectorLambdaFunction<2, std::function<dealii::Tensor<1, 2>(dealii::Point<2> const &, double)>>>(
    [exact](dealii::Point<2> const & X, double t) { return exact.u(X, t); });
  auto v_fn = std::make_shared<
    VectorLambdaFunction<2, std::function<dealii::Tensor<1, 2>(dealii::Point<2> const &, double)>>>(
    [exact](dealii::Point<2> const & X, double t) { return exact.v(X, t); });
  auto a_fn = std::make_shared<
    VectorLambdaFunction<2, std::function<dealii::Tensor<1, 2>(dealii::Point<2> const &, double)>>>(
    [exact](dealii::Point<2> const & X, double t) { return exact.a(X, t); });
  auto f_fn = std::make_shared<
    VectorLambdaFunction<2, std::function<dealii::Tensor<1, 2>(dealii::Point<2> const &, double)>>>(
    [exact](dealii::Point<2> const & X, double t) { return exact.f0(X, t); });
  auto p_fn = std::make_shared<
    ScalarLambdaFunction<2, std::function<double(dealii::Point<2> const &, double)>>>(
    [exact](dealii::Point<2> const & X, double t) { return exact.p(X, t); });

  auto bc = std::make_shared<Structure::BoundaryDescriptor<2>>();
  for(dealii::types::boundary_id bid = 0; bid < 4; ++bid)
  {
    if(bid % 2 == 0)
    {
      bc->dirichlet_bc.emplace(
        bid,
        std::make_shared<VectorLambdaFunction<
          2,
          std::function<dealii::Tensor<1, 2>(dealii::Point<2> const &, double)>>>(
          [exact](dealii::Point<2> const & X, double t) { return exact.u(X, t); }));
      bc->dirichlet_bc_initial_acceleration.emplace(
        bid,
        std::make_shared<VectorLambdaFunction<
          2,
          std::function<dealii::Tensor<1, 2>(dealii::Point<2> const &, double)>>>(
          [exact](dealii::Point<2> const & X, double t) { return exact.a(X, t); }));
      bc->dirichlet_bc_acceleration.emplace(
        bid,
        std::make_shared<VectorLambdaFunction<
          2,
          std::function<dealii::Tensor<1, 2>(dealii::Point<2> const &, double)>>>(
          [exact](dealii::Point<2> const & X, double t) { return exact.a(X, t); }));
      bc->dirichlet_bc_component_mask.emplace(bid, dealii::ComponentMask(2, true));
    }
    else
    {
      dealii::Tensor<1, 2> N;
      N[bid / 2] = 1.0;
      auto tr_fn = std::make_shared<VectorLambdaFunction<
        2,
        std::function<dealii::Tensor<1, 2>(dealii::Point<2> const &, double)>>>(
        [exact, N](dealii::Point<2> const & X, double t) { return exact.traction(X, N, t); });
      bc->neumann_bc.emplace(bid, tr_fn);
    }
  }

  auto ff                  = std::make_shared<Structure::FieldFunctions<2>>();
  ff->right_hand_side      = f_fn;
  ff->initial_displacement = u_fn;
  ff->initial_velocity     = v_fn;
  ff->initial_pressure     = p_fn;

  auto md = std::make_shared<Structure::MaterialDescriptor>();
  md->emplace(0,
              std::make_shared<Structure::IncompressibleNeoHookeanData<2>>(
                Structure::MaterialType::IncompressibleNeoHookean,
                exact.mu,
                0.0,
                Structure::Type2D::PlaneStrain));

  auto split_op = std::make_shared<Structure::OperatorConsistentSplitting<2, double>>(
    grid, mapping, bc, ff, md, param, mpi_comm);
  split_op->setup();

  Structure::TimeIntBDFConsistentSplitting<2, double> ti(
    split_op, nullptr, nullptr, param, mpi_comm, true);
  ti.setup(false);
  ti.timeloop();

  SplitErrors out;
  double      linf_J = 0.0, linf_p = 0.0;
  out.err_u = split_op->compute_displacement_l2_error(ti.get_displacement(), *u_fn, t_end);
  split_op->compute_pressure_errors(
    ti.get_pressure(), *p_fn, t_end, false, out.err_p, linf_p, out.err_p_b);
  split_op->compute_volume_error_norms(ti.get_displacement(), out.err_J, linf_J);

  std::cout.rdbuf(old_buf);
  return out;
}

SplitErrors
run_rotating_disk(MPI_Comm const & mpi_comm, bool const include_hdot)
{
  std::ostringstream sink;
  auto * const       old_buf = std::cout.rdbuf(sink.rdbuf());

  double const mu    = 4.0;
  double const rho0  = 1.0;
  double const omega = 1.0;
  double const dt    = 0.02;
  double const t_end = 0.4;

  Structure::Parameters param;
  param.problem_type             = Structure::ProblemType::Unsteady;
  param.large_deformation        = true;
  param.body_force               = false;
  param.density                  = rho0;
  param.start_time               = 0.0;
  param.end_time                 = t_end;
  param.time_step_size           = dt;
  param.temporal_discretization  = Structure::TemporalDiscretizationScheme::BDFConsistentSplitting;
  param.bdf_order                = 2;
  param.bdf_start_with_low_order = false;
  param.grid.triangulation_type  = TriangulationType::Distributed;
  param.grid.element_type        = ElementType::Hypercube;
  param.grid.n_refine_global     = 2;
  param.degree                   = 2;
  param.mapping_degree           = 2;
  param.pressure_degree          = Structure::PressureDegree::MixedOrder;
  param.splitting_include_geometric_rate      = include_hdot;
  param.splitting_leray_factor                = 0.75;
  param.splitting_volume_penalty_factor       = 0.25;
  param.splitting_augmented_lagrangian_factor = 2.0;
  param.newton_solver_data                    = Newton::SolverData(25, 1.e-11, 1.e-9);
  param.solver_data             = SolverData(1000, 1.e-12, 1.e-9, LinearSolver::GMRES, 50);
  param.preconditioner          = Structure::Preconditioner::PointJacobi;
  param.pressure_solver_data    = SolverData(1000, 1.e-12, 1.e-9, LinearSolver::CG, 50);
  param.preconditioner          = Structure::Preconditioner::PointJacobi;
  param.pressure_preconditioner = Structure::Preconditioner::PointJacobi;
  param.check();

  auto grid        = std::make_shared<Grid<2>>();
  auto create_tria = [](dealii::Triangulation<2> &                             tria,
                        std::vector<dealii::GridTools::PeriodicFacePair<
                          typename dealii::Triangulation<2>::cell_iterator>> & periodic_faces,
                        unsigned int const                                     global_ref,
                        std::vector<unsigned int> const &                      local_ref) {
    (void)periodic_faces;
    (void)local_ref;
    dealii::GridGenerator::hyper_ball_balanced(tria, dealii::Point<2>(), 1.0);
    for(auto & cell : tria.active_cell_iterators())
    {
      cell->set_material_id(0);
      for(auto const f : cell->face_indices())
        if(cell->face(f)->at_boundary())
          cell->face(f)->set_all_boundary_ids(1);
    }
    if(global_ref > 0)
      tria.refine_global(global_ref);
  };

  std::shared_ptr<dealii::Mapping<2>>           mapping;
  std::shared_ptr<MultigridMappings<2, double>> mg_mappings;
  GridUtilities::create_triangulation_with_multigrid<2>(
    *grid, mpi_comm, param.grid, false, create_tria, {});
  GridUtilities::create_mapping_with_multigrid(
    mapping, mg_mappings, param.grid.element_type, param.mapping_degree, 1, false);

  auto u_fn = std::make_shared<
    VectorLambdaFunction<2, std::function<dealii::Tensor<1, 2>(dealii::Point<2> const &, double)>>>(
    [omega](dealii::Point<2> const & X, double t) {
      double const         c = std::cos(omega * t);
      double const         s = std::sin(omega * t);
      dealii::Tensor<1, 2> r;
      r[0] = (c - 1.0) * X[0] - s * X[1];
      r[1] = s * X[0] + (c - 1.0) * X[1];
      return r;
    });
  auto v_fn = std::make_shared<
    VectorLambdaFunction<2, std::function<dealii::Tensor<1, 2>(dealii::Point<2> const &, double)>>>(
    [omega](dealii::Point<2> const & X, double t) {
      double const         c = std::cos(omega * t);
      double const         s = std::sin(omega * t);
      dealii::Tensor<1, 2> r;
      r[0] = omega * (-s * X[0] - c * X[1]);
      r[1] = omega * (c * X[0] - s * X[1]);
      return r;
    });
  auto p_fn = std::make_shared<
    ScalarLambdaFunction<2, std::function<double(dealii::Point<2> const &, double)>>>(
    [mu, rho0, omega](dealii::Point<2> const & X, double) {
      return mu - 0.5 * rho0 * omega * omega * (1.0 - X.norm_square());
    });

  auto bc = std::make_shared<Structure::BoundaryDescriptor<2>>();
  bc->neumann_bc.emplace(1, std::make_shared<dealii::Functions::ZeroFunction<2>>(2));

  auto ff                  = std::make_shared<Structure::FieldFunctions<2>>();
  ff->right_hand_side      = std::make_shared<dealii::Functions::ZeroFunction<2>>(2);
  ff->initial_displacement = u_fn;
  ff->initial_velocity     = v_fn;
  ff->initial_pressure     = p_fn;

  auto md = std::make_shared<Structure::MaterialDescriptor>();
  md->emplace(
    0,
    std::make_shared<Structure::IncompressibleNeoHookeanData<2>>(
      Structure::MaterialType::IncompressibleNeoHookean, mu, 0.0, Structure::Type2D::PlaneStrain));

  auto split_op = std::make_shared<Structure::OperatorConsistentSplitting<2, double>>(
    grid, mapping, bc, ff, md, param, mpi_comm);
  split_op->setup();

  Structure::TimeIntBDFConsistentSplitting<2, double> ti(
    split_op, nullptr, nullptr, param, mpi_comm, true);
  ti.setup(false);
  ti.timeloop();

  SplitErrors out;
  double      linf_J = 0.0, linf_p = 0.0;
  out.err_u = split_op->compute_displacement_l2_error(ti.get_displacement(), *u_fn, t_end);
  split_op->compute_pressure_errors(
    ti.get_pressure(), *p_fn, t_end, false, out.err_p, linf_p, out.err_p_b);
  split_op->compute_volume_error_norms(ti.get_displacement(), out.err_J, linf_J);

  std::cout.rdbuf(old_buf);
  return out;
}

class MiniBeamSplittingApp : public Structure::ApplicationBase<2, double>
{
public:
  MiniBeamSplittingApp(MPI_Comm const & comm) : Structure::ApplicationBase<2, double>("", comm)
  {
  }

  void
  parse_parameters() override
  {
  }

  std::shared_ptr<Structure::PostProcessor<2, double>>
  create_postprocessor() override
  {
    Structure::PostProcessorData<2> pp_data;
    return std::make_shared<Structure::PostProcessor<2, double>>(pp_data, this->mpi_comm);
  }

private:
  void
  set_parameters() override
  {
    this->param.problem_type             = Structure::ProblemType::Unsteady;
    this->param.large_deformation        = true;
    this->param.body_force               = false;
    this->param.density                  = 1.0;
    this->param.weak_damping_active      = true;
    this->param.weak_damping_coefficient = 4.0;
    this->param.start_time               = 0.0;
    this->param.end_time                 = 0.2;
    this->param.time_step_size           = 0.025;
    this->param.temporal_discretization =
      Structure::TemporalDiscretizationScheme::BDFConsistentSplitting;
    this->param.bdf_order                             = 2;
    this->param.bdf_start_with_low_order              = true;
    this->param.grid.triangulation_type               = TriangulationType::Distributed;
    this->param.grid.element_type                     = ElementType::Hypercube;
    this->param.grid.n_refine_global                  = 1;
    this->param.degree                                = 2;
    this->param.mapping_degree                        = 1;
    this->param.pressure_degree                       = Structure::PressureDegree::MixedOrder;
    this->param.splitting_leray_factor                = 0.75;
    this->param.splitting_volume_penalty_factor       = 0.25;
    this->param.splitting_augmented_lagrangian_factor = 2.0;
    this->param.newton_solver_data                    = Newton::SolverData(25, 1.e-10, 1.e-8);
    this->param.solver_data             = SolverData(1000, 1.e-12, 1.e-8, LinearSolver::GMRES, 50);
    this->param.preconditioner          = Structure::Preconditioner::PointJacobi;
    this->param.pressure_solver_data    = SolverData(1000, 1.e-12, 1.e-8, LinearSolver::CG, 50);
    this->param.pressure_preconditioner = Structure::Preconditioner::PointJacobi;
  }

  void
  create_grid(Grid<2> &                                       grid,
              std::shared_ptr<dealii::Mapping<2>> &           mapping,
              std::shared_ptr<MultigridMappings<2, double>> & mg_mappings) override
  {
    auto create_tria = [](dealii::Triangulation<2> &                             tria,
                          std::vector<dealii::GridTools::PeriodicFacePair<
                            typename dealii::Triangulation<2>::cell_iterator>> & periodic_faces,
                          unsigned int const                                     global_ref,
                          std::vector<unsigned int> const &                      local_ref) {
      (void)periodic_faces;
      (void)local_ref;
      dealii::GridGenerator::subdivided_hyper_rectangle(
        tria, {4u, 1u}, dealii::Point<2>(0.0, 0.0), dealii::Point<2>(4.0, 1.0), true);
      for(auto & cell : tria.active_cell_iterators())
        cell->set_material_id(0);
      if(global_ref > 0)
        tria.refine_global(global_ref);
    };

    GridUtilities::create_triangulation_with_multigrid<2>(
      grid, this->mpi_comm, this->param.grid, false, create_tria, {});
    GridUtilities::create_mapping_with_multigrid(
      mapping, mg_mappings, this->param.grid.element_type, this->param.mapping_degree, 1, false);
  }

  void
  set_boundary_descriptor() override
  {
    this->boundary_descriptor->dirichlet_bc.emplace(
      0, std::make_shared<dealii::Functions::ZeroFunction<2>>(2));
    this->boundary_descriptor->dirichlet_bc_initial_acceleration.emplace(
      0, std::make_shared<dealii::Functions::ZeroFunction<2>>(2));
    this->boundary_descriptor->dirichlet_bc_component_mask.emplace(0,
                                                                   dealii::ComponentMask(2, true));

    auto end_load = std::make_shared<
      VectorLambdaFunction<2,
                           std::function<dealii::Tensor<1, 2>(dealii::Point<2> const &, double)>>>(
      [](dealii::Point<2> const &, double t) {
        dealii::Tensor<1, 2> tr;
        tr[1] = 0.2 * std::min(1.0, t / 0.1);
        return tr;
      });
    this->boundary_descriptor->neumann_bc.emplace(1, end_load);
    this->boundary_descriptor->neumann_bc.emplace(
      2, std::make_shared<dealii::Functions::ZeroFunction<2>>(2));
    this->boundary_descriptor->neumann_bc.emplace(
      3, std::make_shared<dealii::Functions::ZeroFunction<2>>(2));
  }

  void
  set_material_descriptor() override
  {
    this->material_descriptor->emplace(0,
                                       std::make_shared<Structure::IncompressibleNeoHookeanData<2>>(
                                         Structure::MaterialType::IncompressibleNeoHookean,
                                         4.0,
                                         0.0,
                                         Structure::Type2D::PlaneStrain));
  }

  void
  set_field_functions() override
  {
    this->field_functions->right_hand_side =
      std::make_shared<dealii::Functions::ZeroFunction<2>>(2);
    this->field_functions->initial_displacement =
      std::make_shared<dealii::Functions::ZeroFunction<2>>(2);
    this->field_functions->initial_velocity =
      std::make_shared<dealii::Functions::ZeroFunction<2>>(2);
  }
};

/*
 * Isochoric uniaxial stretch of the unit block with symmetry conditions on
 * X_1 = 0 and X_2 = 0, a traction-free top, and a Robin normal spring k,
 * normal dashpot c, and follower exterior pressure p_ext on X_1 = 1. The
 * quasi-static equilibrium x = (lambda X_1, X_2 / lambda) satisfies
 *   mu (lambda - lambda^{-3}) + k (lambda - 1) + p_ext / lambda = 0,
 * with p = mu / lambda^2. The load is ramped and damped to the static limit.
 */
struct RobinBlockResult
{
  double      lambda = 1.0;
  SplitErrors errors;
};

RobinBlockResult
run_robin_block(MPI_Comm const & mpi_comm, Structure::Preconditioner const preconditioner)
{
  std::ostringstream sink;
  auto * const       old_buf = std::cout.rdbuf(sink.rdbuf());

  // Spring stiffness, dashpot coefficient, and follower exterior pressure.
  double const k      = 2.0;
  double const c      = 2.0;
  double const p_ext  = -0.5;
  double const mu     = 1.0;
  double const rho0   = 1.0;
  double const t_ramp = 1.0;
  double const t_end  = 8.0;

  // Newton iteration for the stretch lambda.
  double lambda = 1.0;
  for(unsigned int it = 0; it < 50; ++it)
  {
    double const f  = mu * (lambda - std::pow(lambda, -3)) + k * (lambda - 1.0) + p_ext / lambda;
    double const df = mu * (1.0 + 3.0 * std::pow(lambda, -4)) + k - p_ext / (lambda * lambda);
    lambda -= f / df;
  }

  Structure::Parameters param;
  param.problem_type             = Structure::ProblemType::Unsteady;
  param.large_deformation        = true;
  param.body_force               = false;
  param.pull_back_traction       = true;
  param.density                  = rho0;
  param.weak_damping_active      = true;
  param.weak_damping_coefficient = 2.0;
  param.start_time               = 0.0;
  param.end_time                 = t_end;
  param.time_step_size           = 0.05;
  param.temporal_discretization  = Structure::TemporalDiscretizationScheme::BDFConsistentSplitting;
  param.bdf_order                = 2;
  param.bdf_start_with_low_order = true;
  param.grid.triangulation_type  = TriangulationType::Distributed;
  param.grid.element_type        = ElementType::Hypercube;
  param.grid.n_refine_global     = 2;
  param.degree                   = 2;
  param.mapping_degree           = 1;
  param.mapping_degree_coarse_grids             = 1;
  param.pressure_degree                         = Structure::PressureDegree::MixedOrder;
  param.splitting_leray_factor                  = 0.75;
  param.splitting_volume_penalty_factor         = 0.25;
  param.splitting_leray_factor_startup          = 1.0;
  param.splitting_volume_penalty_factor_startup = 0.5;
  param.splitting_augmented_lagrangian_factor   = 10.0;
  param.splitting_print_step_diagnostics        = true;
  param.newton_solver_data                      = Newton::SolverData(25, 1.e-11, 1.e-9);
  param.solver_data                  = SolverData(1000, 1.e-12, 1.e-9, LinearSolver::GMRES, 50);
  param.pressure_solver_data         = SolverData(1000, 1.e-12, 1.e-9, LinearSolver::CG, 50);
  param.preconditioner               = preconditioner;
  param.pressure_preconditioner      = preconditioner;
  param.multigrid_data.type          = MultigridType::hpMG;
  param.pressure_multigrid_data.type = MultigridType::hpMG;
  param.check();

  auto grid        = std::make_shared<Grid<2>>();
  auto create_tria = [](dealii::Triangulation<2> &                             tria,
                        std::vector<dealii::GridTools::PeriodicFacePair<
                          typename dealii::Triangulation<2>::cell_iterator>> & periodic_faces,
                        unsigned int const                                     global_ref,
                        std::vector<unsigned int> const &                      local_ref) {
    (void)periodic_faces;
    (void)local_ref;
    dealii::GridGenerator::hyper_cube(tria, 0.0, 1.0, true /* colorize */);
    for(auto & cell : tria.active_cell_iterators())
      cell->set_material_id(0);
    if(global_ref > 0)
      tria.refine_global(global_ref);
  };

  std::shared_ptr<dealii::Mapping<2>>           mapping;
  std::shared_ptr<MultigridMappings<2, double>> mg_mappings;
  GridUtilities::create_triangulation_with_multigrid<2>(
    *grid, mpi_comm, param.grid, param.involves_h_multigrid(), create_tria, {});
  GridUtilities::create_mapping_with_multigrid(mapping,
                                               mg_mappings,
                                               param.grid.element_type,
                                               param.mapping_degree,
                                               param.mapping_degree_coarse_grids,
                                               param.involves_h_multigrid());

  auto bc = std::make_shared<Structure::BoundaryDescriptor<2>>();
  for(unsigned int const bid : {0u, 2u})
  {
    std::vector<bool> mask(2, false);
    mask[bid / 2] = true;
    bc->dirichlet_bc.emplace(bid, std::make_shared<dealii::Functions::ZeroFunction<2>>(2));
    bc->dirichlet_bc_initial_acceleration.emplace(
      bid, std::make_shared<dealii::Functions::ZeroFunction<2>>(2));
    bc->dirichlet_bc_acceleration.emplace(bid,
                                          std::make_shared<dealii::Functions::ZeroFunction<2>>(2));
    bc->dirichlet_bc_component_mask.emplace(bid, dealii::ComponentMask(mask));
  }
  bc->robin_bc.emplace(1,
                       Structure::RobinParameters(true /* velocity_normal_projection */,
                                                  true /* displacement_normal_projection */,
                                                  c,
                                                  k,
                                                  p_ext,
                                                  t_ramp));
  bc->neumann_bc.emplace(3, std::make_shared<dealii::Functions::ZeroFunction<2>>(2));

  auto ff                  = std::make_shared<Structure::FieldFunctions<2>>();
  ff->right_hand_side      = std::make_shared<dealii::Functions::ZeroFunction<2>>(2);
  ff->initial_displacement = std::make_shared<dealii::Functions::ZeroFunction<2>>(2);
  ff->initial_velocity     = std::make_shared<dealii::Functions::ZeroFunction<2>>(2);
  ff->initial_pressure     = std::make_shared<dealii::Functions::ConstantFunction<2>>(mu);

  auto md = std::make_shared<Structure::MaterialDescriptor>();
  md->emplace(
    0,
    std::make_shared<Structure::IncompressibleNeoHookeanData<2>>(
      Structure::MaterialType::IncompressibleNeoHookean, mu, 0.0, Structure::Type2D::PlaneStrain));

  auto split_op = std::make_shared<Structure::OperatorConsistentSplitting<2, double>>(
    grid, mapping, bc, ff, md, param, mpi_comm, mg_mappings);
  split_op->setup();

  Structure::TimeIntBDFConsistentSplitting<2, double> ti(
    split_op, nullptr, nullptr, param, mpi_comm, true /* is_test */);
  ti.setup(false);
  try
  {
    ti.timeloop();
  }
  catch(...)
  {
    std::cout.rdbuf(old_buf);
    throw;
  }

  auto u_fn = std::make_shared<
    VectorLambdaFunction<2, std::function<dealii::Tensor<1, 2>(dealii::Point<2> const &, double)>>>(
    [lambda](dealii::Point<2> const & X, double) {
      dealii::Tensor<1, 2> r;
      r[0] = (lambda - 1.0) * X[0];
      r[1] = (1.0 / lambda - 1.0) * X[1];
      return r;
    });
  auto p_fn = std::make_shared<
    ScalarLambdaFunction<2, std::function<double(dealii::Point<2> const &, double)>>>(
    [mu, lambda](dealii::Point<2> const &, double) { return mu / (lambda * lambda); });

  RobinBlockResult out;
  out.lambda            = lambda;
  out.errors.iterations = ti.get_average_iterations();
  double linf_J = 0.0, linf_p = 0.0;
  out.errors.err_u = split_op->compute_displacement_l2_error(ti.get_displacement(), *u_fn, t_end);
  split_op->compute_pressure_errors(
    ti.get_pressure(), *p_fn, t_end, false, out.errors.err_p, linf_p, out.errors.err_p_b);
  split_op->compute_volume_error_norms(ti.get_displacement(), out.errors.err_J, linf_J);

  std::cout.rdbuf(old_buf);
  return out;
}

/*
 * Inflation of a thick-walled incompressible neo-Hookean tube in plane strain:
 * quarter annulus A <= R <= B of axial length L with symmetry conditions on
 * X_1 = 0, X_2 = 0 and both end faces, follower pressure p_in on R = A, and a
 * normal Robin spring k with normal dashpot c on R = B. With d = a^2 - A^2,
 * r^2 = R^2 + d and the hoop stretch lambda = r / R, radial equilibrium gives
 *   sigma_r(r) = -p_in + mu/2 [ln((s - d)/s) - d/s]_{s = a^2}^{s = r^2},
 * and the inner radius a solves sigma_r(b) = -k (b - B) B / b. The physical
 * pressure is p = mu / lambda^2 - sigma_r. The load is ramped and damped to
 * the static limit.
 */
struct TubeResult
{
  double      u_inner = 0.0;
  SplitErrors errors;
};

TubeResult
run_pressurized_tube(MPI_Comm const &                mpi_comm,
                     Structure::Preconditioner const preconditioner,
                     unsigned int const              n_refine)
{
  std::ostringstream sink;
  auto * const       old_buf = std::cout.rdbuf(sink.rdbuf());

  double const A      = 1.0;
  double const B      = 1.5;
  double const L      = 0.25;
  double const mu     = 1.0;
  double const rho0   = 1.0;
  double const p_in   = 0.3;
  double const k      = 1.0;
  double const c      = 1.0;
  double const t_ramp = 1.0;
  double const t_end  = 16.0;

  // Bisection for the deformed inner radius a.
  auto const sigma_r_jump = [mu](double const d, double const s0, double const s1) {
    auto const F = [d](double const s) { return std::log((s - d) / s) - d / s; };
    return 0.5 * mu * (F(s1) - F(s0));
  };
  auto const residual = [&](double const a) {
    double const d = a * a - A * A;
    double const b = std::sqrt(B * B + d);
    return -p_in + sigma_r_jump(d, a * a, b * b) + k * (b - B) * B / b;
  };
  double lo = A, hi = 3.0 * A;
  for(unsigned int it = 0; it < 200; ++it)
  {
    double const m = 0.5 * (lo + hi);
    if(residual(lo) * residual(m) <= 0.0)
      hi = m;
    else
      lo = m;
  }
  double const a = 0.5 * (lo + hi);
  double const d = a * a - A * A;

  Structure::Parameters param;
  param.problem_type             = Structure::ProblemType::Unsteady;
  param.large_deformation        = true;
  param.body_force               = false;
  param.pull_back_traction       = true;
  param.density                  = rho0;
  param.weak_damping_active      = true;
  param.weak_damping_coefficient = 2.0;
  param.start_time               = 0.0;
  param.end_time                 = t_end;
  param.time_step_size           = 0.05;
  param.temporal_discretization  = Structure::TemporalDiscretizationScheme::BDFConsistentSplitting;
  param.bdf_order                = 2;
  param.bdf_start_with_low_order = true;
  param.grid.triangulation_type  = TriangulationType::Distributed;
  param.grid.element_type        = ElementType::Hypercube;
  param.grid.n_refine_global     = n_refine;
  param.degree                   = 2;
  param.mapping_degree           = 2;
  param.mapping_degree_coarse_grids             = 2;
  param.pressure_degree                         = Structure::PressureDegree::MixedOrder;
  param.splitting_leray_factor                  = 0.75;
  param.splitting_volume_penalty_factor         = 0.25;
  param.splitting_leray_factor_startup          = 1.0;
  param.splitting_volume_penalty_factor_startup = 0.5;
  param.splitting_augmented_lagrangian_factor   = 10.0;
  param.newton_solver_data                      = Newton::SolverData(25, 1.e-11, 1.e-9);
  param.solver_data                  = SolverData(1000, 1.e-12, 1.e-9, LinearSolver::GMRES, 50);
  param.pressure_solver_data         = SolverData(1000, 1.e-12, 1.e-9, LinearSolver::CG, 50);
  param.preconditioner               = preconditioner;
  param.pressure_preconditioner      = preconditioner;
  param.multigrid_data.type          = MultigridType::hpMG;
  param.pressure_multigrid_data.type = MultigridType::hpMG;
  param.check();

  auto grid = std::make_shared<Grid<3>>();
  auto create_tria =
    [A, B, L](dealii::Triangulation<3> &                             tria,
              std::vector<dealii::GridTools::PeriodicFacePair<
                typename dealii::Triangulation<3>::cell_iterator>> & periodic_faces,
              unsigned int const                                     global_ref,
              std::vector<unsigned int> const &                      local_ref) {
      (void)periodic_faces;
      (void)local_ref;
      dealii::Triangulation<2> annulus;
      dealii::GridGenerator::quarter_hyper_shell(annulus, dealii::Point<2>(), A, B, 2);
      dealii::GridGenerator::extrude_triangulation(annulus, 2, L, tria);

      double const tol = 1.e-8;
      for(auto & cell : tria.active_cell_iterators())
      {
        cell->set_material_id(0);
        for(auto const & face : cell->face_iterators())
        {
          if(not face->at_boundary())
            continue;
          dealii::Point<3> const x = face->center();
          if(std::abs(x[2]) < tol)
            face->set_boundary_id(4);
          else if(std::abs(x[2] - L) < tol)
            face->set_boundary_id(5);
          else if(std::abs(x[0]) < tol)
            face->set_boundary_id(2);
          else if(std::abs(x[1]) < tol)
            face->set_boundary_id(3);
          else if(std::hypot(x[0], x[1]) < 0.5 * (A + B))
            face->set_boundary_id(0);
          else
            face->set_boundary_id(1);
        }
      }
      tria.set_all_manifold_ids(0);
      tria.set_manifold(0, dealii::CylindricalManifold<3>(2));

      if(global_ref > 0)
        tria.refine_global(global_ref);
    };

  std::shared_ptr<dealii::Mapping<3>>           mapping;
  std::shared_ptr<MultigridMappings<3, double>> mg_mappings;
  GridUtilities::create_triangulation_with_multigrid<3>(
    *grid, mpi_comm, param.grid, param.involves_h_multigrid(), create_tria, {});
  GridUtilities::create_mapping_with_multigrid(mapping,
                                               mg_mappings,
                                               param.grid.element_type,
                                               param.mapping_degree,
                                               param.mapping_degree_coarse_grids,
                                               param.involves_h_multigrid());

  auto bc = std::make_shared<Structure::BoundaryDescriptor<3>>();
  for(unsigned int const bid : {2u, 3u, 4u, 5u})
  {
    std::vector<bool> mask(3, false);
    mask[bid < 4 ? bid - 2 : 2] = true;
    bc->dirichlet_bc.emplace(bid, std::make_shared<dealii::Functions::ZeroFunction<3>>(3));
    bc->dirichlet_bc_initial_acceleration.emplace(
      bid, std::make_shared<dealii::Functions::ZeroFunction<3>>(3));
    bc->dirichlet_bc_acceleration.emplace(bid,
                                          std::make_shared<dealii::Functions::ZeroFunction<3>>(3));
    bc->dirichlet_bc_component_mask.emplace(bid, dealii::ComponentMask(mask));
  }
  bc->robin_bc.emplace(0,
                       Structure::RobinParameters(true /* velocity_normal_projection */,
                                                  true /* displacement_normal_projection */,
                                                  0.0,
                                                  0.0,
                                                  p_in,
                                                  t_ramp));
  bc->robin_bc.emplace(1,
                       Structure::RobinParameters(true /* velocity_normal_projection */,
                                                  true /* displacement_normal_projection */,
                                                  c,
                                                  k,
                                                  0.0,
                                                  t_ramp));

  auto ff                  = std::make_shared<Structure::FieldFunctions<3>>();
  ff->right_hand_side      = std::make_shared<dealii::Functions::ZeroFunction<3>>(3);
  ff->initial_displacement = std::make_shared<dealii::Functions::ZeroFunction<3>>(3);
  ff->initial_velocity     = std::make_shared<dealii::Functions::ZeroFunction<3>>(3);
  ff->initial_pressure     = std::make_shared<dealii::Functions::ConstantFunction<3>>(mu);

  auto md = std::make_shared<Structure::MaterialDescriptor>();
  md->emplace(
    0,
    std::make_shared<Structure::IncompressibleNeoHookeanData<3>>(
      Structure::MaterialType::IncompressibleNeoHookean, mu, 0.0, Structure::Type2D::Undefined));

  auto split_op = std::make_shared<Structure::OperatorConsistentSplitting<3, double>>(
    grid, mapping, bc, ff, md, param, mpi_comm, mg_mappings);
  split_op->setup();

  Structure::TimeIntBDFConsistentSplitting<3, double> ti(
    split_op, nullptr, nullptr, param, mpi_comm, true /* is_test */);
  ti.setup(false);
  try
  {
    ti.timeloop();
  }
  catch(...)
  {
    std::cout.rdbuf(old_buf);
    throw;
  }

  auto u_fn = std::make_shared<
    VectorLambdaFunction<3, std::function<dealii::Tensor<1, 3>(dealii::Point<3> const &, double)>>>(
    [d](dealii::Point<3> const & X, double) {
      double const         R = std::hypot(X[0], X[1]);
      double const         s = (std::sqrt(R * R + d) / R) - 1.0;
      dealii::Tensor<1, 3> u;
      u[0] = s * X[0];
      u[1] = s * X[1];
      return u;
    });
  auto p_fn = std::make_shared<
    ScalarLambdaFunction<3, std::function<double(dealii::Point<3> const &, double)>>>(
    [=](dealii::Point<3> const & X, double) {
      double const R2      = X[0] * X[0] + X[1] * X[1];
      double const r2      = R2 + d;
      double const sigma_r = -p_in + sigma_r_jump(d, a * a, r2);
      return mu * R2 / r2 - sigma_r;
    });

  TubeResult out;
  out.u_inner           = a - A;
  out.errors.iterations = ti.get_average_iterations();
  double linf_J = 0.0, linf_p = 0.0;
  out.errors.err_u = split_op->compute_displacement_l2_error(ti.get_displacement(), *u_fn, t_end);
  split_op->compute_pressure_errors(
    ti.get_pressure(), *p_fn, t_end, false, out.errors.err_p, linf_p, out.errors.err_p_b);
  split_op->compute_volume_error_norms(ti.get_displacement(), out.errors.err_J, linf_J);

  std::cout.rdbuf(old_buf);
  return out;
}

void
run_all_tests(MPI_Comm const & mpi_comm)
{
  dealii::ConditionalOStream pcout(std::cout,
                                   dealii::Utilities::MPI::this_mpi_process(mpi_comm) == 0);

  // 1. Temporal BDF1 & BDF2 convergence on 2D mixed-BC isochoric stretch.
  auto const   b1_c     = run_stretch_case<2>(mpi_comm,
                                        3,
                                        Structure::PressureDegree::MixedOrder,
                                        2,
                                        1,
                                        0.02,
                                        0.2,
                                        Structure::CofactorTreatment::Implicit,
                                        false);
  auto const   b1_f     = run_stretch_case<2>(mpi_comm,
                                        3,
                                        Structure::PressureDegree::MixedOrder,
                                        2,
                                        1,
                                        0.01,
                                        0.2,
                                        Structure::CofactorTreatment::Implicit,
                                        false);
  double const eoc_b1_u = std::log2(b1_c.err_u / b1_f.err_u);
  double const eoc_b1_p = std::log2(b1_c.err_p / b1_f.err_p);

  // Shipped default: Baumgarte cap active (dt_* = 0.02, so c0 is reduced on dt = 0.01).
  auto const   b1d_c     = run_stretch_case<2>(mpi_comm,
                                         3,
                                         Structure::PressureDegree::MixedOrder,
                                         2,
                                         1,
                                         0.02,
                                         0.2,
                                         Structure::CofactorTreatment::Implicit,
                                         false,
                                         Structure::Preconditioner::PointJacobi,
                                         MultigridType::hpMG,
                                         false);
  auto const   b1d_f     = run_stretch_case<2>(mpi_comm,
                                         3,
                                         Structure::PressureDegree::MixedOrder,
                                         2,
                                         1,
                                         0.01,
                                         0.2,
                                         Structure::CofactorTreatment::Implicit,
                                         false,
                                         Structure::Preconditioner::PointJacobi,
                                         MultigridType::hpMG,
                                         false);
  double const eoc_b1d_u = std::log2(b1d_c.err_u / b1d_f.err_u);
  double const eoc_b1d_p = std::log2(b1d_c.err_p / b1d_f.err_p);
  double const eoc_b1d_J = std::log2(b1d_c.err_J / b1d_f.err_J);

  auto const   b2_c      = run_stretch_case<2>(mpi_comm,
                                        3,
                                        Structure::PressureDegree::EqualOrder,
                                        2,
                                        2,
                                        0.02,
                                        0.2,
                                        Structure::CofactorTreatment::Implicit,
                                        false);
  auto const   b2_f      = run_stretch_case<2>(mpi_comm,
                                        3,
                                        Structure::PressureDegree::EqualOrder,
                                        2,
                                        2,
                                        0.01,
                                        0.2,
                                        Structure::CofactorTreatment::Implicit,
                                        false);
  double const eoc_b2_u  = std::log2(b2_c.err_u / b2_f.err_u);
  double const eoc_b2_p  = std::log2(b2_c.err_p / b2_f.err_p);
  double const eoc_b2_pb = std::log2(b2_c.err_p_b / b2_f.err_p_b);
  double const eoc_b2_J  = std::log2(b2_c.err_J / b2_f.err_J);

  auto const   ex_c     = run_stretch_case<2>(mpi_comm,
                                        3,
                                        Structure::PressureDegree::MixedOrder,
                                        2,
                                        2,
                                        0.02,
                                        0.2,
                                        Structure::CofactorTreatment::Extrapolated,
                                        false);
  auto const   ex_f     = run_stretch_case<2>(mpi_comm,
                                        3,
                                        Structure::PressureDegree::MixedOrder,
                                        2,
                                        2,
                                        0.01,
                                        0.2,
                                        Structure::CofactorTreatment::Extrapolated,
                                        false);
  double const eoc_ex_u = std::log2(ex_c.err_u / ex_f.err_u);
  double const eoc_ex_p = std::log2(ex_c.err_p / ex_f.err_p);

  pcout << "1. Temporal convergence (2D isochoric stretch, mixed BCs):\n";
  pcout << "  BDF1 order >= 0.90 (u, p):                  "
        << ((eoc_b1_u >= 0.90 and eoc_b1_p >= 0.90) ? "OK" : "FAIL") << "\n";
  pcout << "  BDF1 capped c0 (default) converges:        "
        << ((eoc_b1d_u >= 0.80 and eoc_b1d_p >= 0.75 and eoc_b1d_J >= 0.50) ? "OK" : "FAIL")
        << "\n";
  pcout << "  BDF2 implicit cofactor order >= 1.85:       "
        << ((eoc_b2_u >= 1.95 and eoc_b2_p >= 1.85 and eoc_b2_pb >= 1.65 and eoc_b2_J >= 1.90) ?
              "OK" :
              "FAIL")
        << "\n";
  pcout << "  BDF2 extrapolated cofactor order >= 1.85:   "
        << ((eoc_ex_u >= 1.85 and eoc_ex_p >= 1.85) ? "OK" : "FAIL") << "\n";

  // 2. Spatial convergence for equal-order Q_1/Q_1 and Q_2/Q_2.
  auto const   s1_c     = run_mms_2d(mpi_comm, 1, Structure::PressureDegree::EqualOrder, 2);
  auto const   s1_f     = run_mms_2d(mpi_comm, 1, Structure::PressureDegree::EqualOrder, 3);
  double const eoc_q1_u = std::log2(s1_c.err_u / s1_f.err_u);
  double const eoc_q1_p = std::log2(s1_c.err_p / s1_f.err_p);

  auto const   s2_c     = run_mms_2d(mpi_comm, 2, Structure::PressureDegree::EqualOrder, 2);
  auto const   s2_f     = run_mms_2d(mpi_comm, 2, Structure::PressureDegree::EqualOrder, 3);
  double const eoc_q2_u = std::log2(s2_c.err_u / s2_f.err_u);
  double const eoc_q2_p = std::log2(s2_c.err_p / s2_f.err_p);

  pcout << "2. Spatial convergence (2D MMS, equal-order CG):\n";
  pcout << "  Q1/Q1 order >= 1.90 (u, p):                 "
        << ((eoc_q1_u >= 1.90 and eoc_q1_p >= 1.90) ? "OK" : "FAIL") << "\n";
  pcout << "  Q2/Q2 order >= 2.80 (u, p):                 "
        << ((eoc_q2_u >= 2.90 and eoc_q2_p >= 2.80) ? "OK" : "FAIL") << "\n";

  // 3. Rotating disk centripetal pressure from H_dot : Grad V.
  auto const disk_with    = run_rotating_disk(mpi_comm, true);
  auto const disk_without = run_rotating_disk(mpi_comm, false);
  pcout << "3. Free-boundary rotating disk:\n";
  pcout << "  Centripetal pressure source H_dot:Grad V:   "
        << ((disk_without.err_p > 15.0 * disk_with.err_p and disk_with.err_p < 5.e-3 and
             disk_with.err_J < 2.e-4) ?
              "OK" :
              "FAIL")
        << "\n";

  // 4. 3D mixed-BC, pure-Dirichlet singular pressure, single precision, and Driver.
  auto const s3_mix = run_stretch_case<3, double>(mpi_comm,
                                                  2,
                                                  Structure::PressureDegree::MixedOrder,
                                                  1,
                                                  2,
                                                  0.02,
                                                  0.1,
                                                  Structure::CofactorTreatment::Implicit,
                                                  false);
  auto const s3_dir = run_stretch_case<3, double>(mpi_comm,
                                                  2,
                                                  Structure::PressureDegree::EqualOrder,
                                                  1,
                                                  2,
                                                  0.02,
                                                  0.1,
                                                  Structure::CofactorTreatment::Implicit,
                                                  true);
  auto const s2_flt = run_stretch_case<2, float>(mpi_comm,
                                                 2,
                                                 Structure::PressureDegree::MixedOrder,
                                                 2,
                                                 2,
                                                 0.02,
                                                 0.1,
                                                 Structure::CofactorTreatment::Implicit,
                                                 false);

  std::ostringstream           sink;
  auto * const                 old_buf = std::cout.rdbuf(sink.rdbuf());
  auto                         app     = std::make_shared<MiniBeamSplittingApp>(mpi_comm);
  Structure::Driver<2, double> driver(mpi_comm, app, true /* is_test */, false);
  driver.setup();
  driver.solve();
  std::cout.rdbuf(old_buf);

  pcout << "4. 3D, singular-pressure, float, and Driver integration:\n";
  pcout << "  3D mixed-BC stretch accuracy & J=1:         "
        << ((s3_mix.err_u < 1.e-4 and s3_mix.err_p < 2.e-3 and s3_mix.err_J < 2.e-4) ? "OK" :
                                                                                       "FAIL")
        << "\n";
  pcout << "  3D all-Dirichlet singular PPE accuracy:     "
        << ((s3_dir.err_u < 1.e-5 and s3_dir.err_p < 1.e-3 and s3_dir.err_J < 1.e-4) ? "OK" :
                                                                                       "FAIL")
        << "\n";
  pcout << "  Single-precision float execution:           "
        << ((s2_flt.err_u < 5.e-4 and s2_flt.err_J < 5.e-4) ? "OK" : "FAIL") << "\n";
  pcout << "  Structure::Driver self-starting execution:  OK\n";

  // 5. Preconditioners: AMG and hp-multigrid reproduce the Jacobi solution, and
  // the multigrid iteration counts stay bounded under refinement.
  auto run_prec =
    [&](unsigned int const n_ref, Structure::Preconditioner prec, MultigridType mg_type) {
      return run_stretch_case<2, double>(mpi_comm,
                                         2,
                                         Structure::PressureDegree::MixedOrder,
                                         n_ref,
                                         2,
                                         0.02,
                                         0.1,
                                         Structure::CofactorTreatment::Implicit,
                                         false,
                                         prec,
                                         mg_type);
    };
  auto const jac_c = run_prec(2, Structure::Preconditioner::PointJacobi, MultigridType::hpMG);
  auto const jac_f = run_prec(4, Structure::Preconditioner::PointJacobi, MultigridType::hpMG);
  auto const amg_f = run_prec(4, Structure::Preconditioner::AMG, MultigridType::hpMG);
  auto const pmg_f = run_prec(4, Structure::Preconditioner::Multigrid, MultigridType::pMG);
  auto const hpm_c = run_prec(2, Structure::Preconditioner::Multigrid, MultigridType::hpMG);
  auto const hpm_f = run_prec(4, Structure::Preconditioner::Multigrid, MultigridType::hpMG);

  auto const same_solution = [&](SplitErrors const & a) {
    return std::abs(a.err_u - jac_f.err_u) <= 1.e-6 * jac_f.err_u + 1.e-12 and
           std::abs(a.err_p - jac_f.err_p) <= 1.e-5 * jac_f.err_p + 1.e-10;
  };

  if(std::getenv("EXADG_SPLITTING_PRINT_ITERATIONS") != nullptr)
  {
    for(auto const & [name, r] :
        std::vector<std::pair<std::string, SplitErrors>>{{"Jacobi n_ref=2", jac_c},
                                                         {"Jacobi n_ref=4", jac_f},
                                                         {"AMG    n_ref=4", amg_f},
                                                         {"pMG    n_ref=4", pmg_f},
                                                         {"hpMG   n_ref=2", hpm_c},
                                                         {"hpMG   n_ref=4", hpm_f}})
      pcout << "  " << name << ": newton " << r.iterations[0] << " lin_mom " << r.iterations[1]
            << " ppe " << r.iterations[2] << " err_u " << r.err_u << " err_p " << r.err_p << "\n";
  }

  pcout << "5. Preconditioners (2D stretch, Q2/Q1, BDF2):\n";
  pcout << "  AMG and multigrid reproduce Jacobi:         "
        << ((same_solution(amg_f) and same_solution(pmg_f) and same_solution(hpm_f)) ? "OK" :
                                                                                       "FAIL")
        << "\n";
  pcout << "  hp-multigrid iterations h-robust:           "
        << ((hpm_f.iterations[2] <= 1.5 * hpm_c.iterations[2] + 1.0 and
             hpm_f.iterations[1] <= 1.5 * hpm_c.iterations[1] + 1.0 and
             hpm_f.iterations[2] < 0.5 * jac_f.iterations[2]) ?
              "OK" :
              "FAIL")
        << "\n";

  // 6. Robin spring, dashpot, and follower pressure in the static limit.
  auto const robin_jac = run_robin_block(mpi_comm, Structure::Preconditioner::PointJacobi);
  auto const robin_mg  = run_robin_block(mpi_comm, Structure::Preconditioner::Multigrid);
  if(std::getenv("EXADG_SPLITTING_PRINT_ITERATIONS") != nullptr)
  {
    for(auto const & r : {robin_jac, robin_mg})
      pcout << "  Robin: lambda " << r.lambda << " err_u " << r.errors.err_u << " err_p "
            << r.errors.err_p << " err_p_b " << r.errors.err_p_b << " err_J " << r.errors.err_J
            << " lin_mom " << r.errors.iterations[1] << " ppe " << r.errors.iterations[2] << "\n";
  }
  double const u_scale = robin_jac.lambda - 1.0;
  pcout << "6. Robin spring-dashpot-pressure boundary (static limit):\n";
  pcout << "  Jacobi and multigrid match exact stretch:   "
        << ((robin_jac.errors.err_u < 1.e-3 * u_scale and
             robin_mg.errors.err_u < 1.e-3 * u_scale and robin_jac.errors.err_p < 1.e-3 and
             robin_mg.errors.err_p < 1.e-3) ?
              "OK" :
              "FAIL")
        << "\n";

  // 7. 3D pressurized thick-walled tube with Robin outer support.
  auto const tube_c  = run_pressurized_tube(mpi_comm, Structure::Preconditioner::PointJacobi, 1);
  auto const tube_f  = run_pressurized_tube(mpi_comm, Structure::Preconditioner::PointJacobi, 2);
  auto const tube_mg = run_pressurized_tube(mpi_comm, Structure::Preconditioner::Multigrid, 2);
  if(std::getenv("EXADG_SPLITTING_PRINT_ITERATIONS") != nullptr)
  {
    for(auto const & r : {tube_c, tube_f, tube_mg})
      pcout << "  Tube: u_inner " << r.u_inner << " err_u " << r.errors.err_u << " err_p "
            << r.errors.err_p << " err_p_b " << r.errors.err_p_b << " err_J " << r.errors.err_J
            << " lin_mom " << r.errors.iterations[1] << " ppe " << r.errors.iterations[2] << "\n";
  }
  auto const same = [](double const x, double const y) {
    return std::abs(x - y) <= 1.e-3 * std::abs(y);
  };
  pcout << "7. 3D pressurized tube, Robin outer support (static limit):\n";
  pcout << "  Exact inflation, order >= 1.8 (u, p, J):    "
        << ((tube_f.errors.err_u < 1.e-4 * tube_f.u_inner and
             std::log2(tube_c.errors.err_u / tube_f.errors.err_u) >= 1.8 and
             std::log2(tube_c.errors.err_p / tube_f.errors.err_p) >= 1.8 and
             std::log2(tube_c.errors.err_J / tube_f.errors.err_J) >= 1.8) ?
              "OK" :
              "FAIL")
        << "\n";
  pcout << "  Multigrid matches Jacobi, fewer iterations: "
        << ((same(tube_mg.errors.err_u, tube_f.errors.err_u) and
             same(tube_mg.errors.err_p, tube_f.errors.err_p) and
             tube_mg.errors.iterations[1] < tube_f.errors.iterations[1] and
             tube_mg.errors.iterations[2] < tube_f.errors.iterations[2]) ?
              "OK" :
              "FAIL")
        << "\n";

  // 8. Meshes with several types of cells.
  auto const run_mms_rates = [&](ElementType const element_type, unsigned int const degree) {
    auto const c =
      run_mms_2d(mpi_comm, degree, Structure::PressureDegree::EqualOrder, 1, element_type);
    auto const f =
      run_mms_2d(mpi_comm, degree, Structure::PressureDegree::EqualOrder, 2, element_type);

    std::pair<double, double> const rates(std::log2(c.err_u / f.err_u),
                                          std::log2(c.err_p / f.err_p));
    if(std::getenv("EXADG_SPLITTING_PRINT_ITERATIONS") != nullptr)
      pcout << "  " << Utilities::enum_to_string(element_type) << " degree " << degree << ": err_u "
            << f.err_u << " order " << rates.first << " err_p " << f.err_p << " order "
            << rates.second << "\n";
    return rates;
  };
  auto const run_stretch_3d = [&](ElementType const               element_type,
                                  bool const                      all_dirichlet,
                                  Structure::Preconditioner const preconditioner) {
    auto const result = run_stretch_case<3, double>(mpi_comm,
                                                    2,
                                                    Structure::PressureDegree::MixedOrder,
                                                    0,
                                                    2,
                                                    0.02,
                                                    0.1,
                                                    Structure::CofactorTreatment::Implicit,
                                                    all_dirichlet,
                                                    preconditioner,
                                                    MultigridType::hpMG,
                                                    true,
                                                    element_type);
    if(std::getenv("EXADG_SPLITTING_PRINT_ITERATIONS") != nullptr)
      pcout << "  " << Utilities::enum_to_string(element_type) << " 3D: err_u " << result.err_u
            << " err_p " << result.err_p << " err_J " << result.err_J << " lin_mom "
            << result.iterations[1] << " ppe " << result.iterations[2] << "\n";
    return result;
  };

  auto const mixed_1 = run_mms_rates(ElementType::Mixed, 1);
  auto const mixed_2 = run_mms_rates(ElementType::Mixed, 2);
  auto const mixed_3d =
    run_stretch_3d(ElementType::Mixed, false, Structure::Preconditioner::PointJacobi);
  auto const mixed_dir =
    run_stretch_3d(ElementType::Mixed, true, Structure::Preconditioner::PointJacobi);
  auto const mixed_amg = run_stretch_3d(ElementType::Mixed, false, Structure::Preconditioner::AMG);

  pcout << "8. Mixed meshes (quadrilaterals and triangles; all types of cells in 3D):\n";
  pcout << "  Equal-order k = 1, 2 orders (u, p):         "
        << ((mixed_1.first >= 1.90 and mixed_1.second >= 1.90 and mixed_2.first >= 2.90 and
             mixed_2.second >= 2.80) ?
              "OK" :
              "FAIL")
        << "\n";
  pcout << "  3D mixed-BC and all-Dirichlet accuracy:     "
        << ((mixed_3d.err_u < 1.e-4 and mixed_3d.err_p < 2.e-3 and mixed_3d.err_J < 2.e-4 and
             mixed_dir.err_u < 1.e-5 and mixed_dir.err_p < 2.e-3 and mixed_dir.err_J < 1.e-4) ?
              "OK" :
              "FAIL")
        << "\n";
  pcout << "  3D AMG reproduces Jacobi:                   "
        << ((std::abs(mixed_amg.err_u - mixed_3d.err_u) <= 1.e-5 * mixed_3d.err_u and
             std::abs(mixed_amg.err_p - mixed_3d.err_p) <= 1.e-5 * mixed_3d.err_p) ?
              "OK" :
              "FAIL")
        << "\n";

  // 9. Multigrid on simplex and mixed meshes.
  auto const run_multigrid = [&]<int dim>(std::integral_constant<int, dim>,
                                          ElementType const               element_type,
                                          unsigned int const              n_ref,
                                          Structure::Preconditioner const preconditioner) {
    auto const result = run_stretch_case<dim, double>(mpi_comm,
                                                      2,
                                                      Structure::PressureDegree::MixedOrder,
                                                      n_ref,
                                                      2,
                                                      0.02,
                                                      0.04,
                                                      Structure::CofactorTreatment::Implicit,
                                                      false,
                                                      preconditioner,
                                                      MultigridType::hpMG,
                                                      true,
                                                      element_type);
    if(std::getenv("EXADG_SPLITTING_PRINT_ITERATIONS") != nullptr)
      pcout << "  " << Utilities::enum_to_string(element_type) << " " << dim << "D n_ref=" << n_ref
            << " " << Utilities::enum_to_string(preconditioner) << ": err_u " << result.err_u
            << " err_p " << result.err_p << " lin_mom " << result.iterations[1] << " ppe "
            << result.iterations[2] << "\n";
    return result;
  };
  auto const multigrid_ok = [&]<int dim>(std::integral_constant<int, dim> const d,
                                         ElementType const                      element_type,
                                         unsigned int const                     n_ref) {
    using Structure::Preconditioner;
    auto const jac  = run_multigrid(d, element_type, n_ref, Preconditioner::PointJacobi);
    auto const mg_c = run_multigrid(d, element_type, n_ref - 1, Preconditioner::Multigrid);
    auto const mg_f = run_multigrid(d, element_type, n_ref, Preconditioner::Multigrid);

    bool const same_solution = std::abs(mg_f.err_u - jac.err_u) <= 1.e-5 * jac.err_u and
                               std::abs(mg_f.err_p - jac.err_p) <= 1.e-5 * jac.err_p;
    bool const h_robust = mg_f.iterations[1] <= 1.5 * mg_c.iterations[1] + 1.0 and
                          mg_f.iterations[2] <= 1.5 * mg_c.iterations[2] + 1.0 and
                          mg_f.iterations[2] < jac.iterations[2];
    return same_solution and h_robust;
  };

  pcout << "9. Multigrid on simplex and mixed meshes reproduces Jacobi, h-robust:\n";
  for(auto const element_type : {ElementType::Simplex, ElementType::Mixed})
  {
    bool const ok_2d = multigrid_ok(std::integral_constant<int, 2>(), element_type, 3);
    bool const ok_3d = multigrid_ok(std::integral_constant<int, 3>(), element_type, 1);
    pcout << "  " << Utilities::enum_to_string(element_type) << " 2D: " << (ok_2d ? "OK" : "FAIL")
          << ", 3D: " << (ok_3d ? "OK" : "FAIL") << "\n";
  }
}

} // namespace
} // namespace ExaDG

int
main(int argc, char ** argv)
{
  dealii::Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);
  ExaDG::run_all_tests(MPI_COMM_WORLD);
  return 0;
}
