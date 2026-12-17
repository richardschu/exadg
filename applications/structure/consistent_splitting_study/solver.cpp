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
 * Study driver for the matrix-free BDF consistent splitting formulation of
 * incompressible finite-strain hyperelasticity and its monolithic mixed
 * saddle-point reference. Configured via a single JSON input file.
 */

// C/C++
#include <sys/resource.h>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

// Boost
#include <boost/property_tree/json_parser.hpp>
#include <boost/property_tree/ptree.hpp>

// deal.II
#include <cstdint>
#include <deal.II/base/conditional_ostream.h>
#include <deal.II/base/function.h>
#include <deal.II/base/mpi.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/base/timer.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping_q.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/manifold_lib.h>
#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/lac/sparse_direct.h>
#include <deal.II/lac/sparse_matrix.h>
#include <deal.II/lac/sparsity_pattern.h>
#include <deal.II/lac/vector.h>
#include <deal.II/numerics/data_out.h>
#include <deal.II/numerics/vector_tools.h>

// ExaDG
#include <exadg/grid/grid_utilities.h>
#include <exadg/structure/material/library/incompressible_neo_hookean.h>
#include <exadg/structure/spatial_discretization/operator_consistent_splitting.h>
#include <exadg/structure/time_integration/time_int_bdf_consistent_splitting.h>

namespace ExaDG
{
namespace
{
using PTree = boost::property_tree::ptree;

double
get_peak_rss_mb()
{
  struct rusage ru;
  if(getrusage(RUSAGE_SELF, &ru) == 0)
    return static_cast<double>(ru.ru_maxrss) / 1024.0;
  return 0.0;
}

template<int dim, typename Fn>
class VectorLambdaFunction : public dealii::Function<dim>
{
public:
  explicit VectorLambdaFunction(Fn fn_in) : dealii::Function<dim>(dim), fn(std::move(fn_in))
  {
  }

  double
  value(dealii::Point<dim> const & p, unsigned int const c = 0) const override
  {
    return fn(p, this->get_time())[c];
  }

private:
  Fn fn;
};

template<int dim, typename Fn>
class ScalarLambdaFunction : public dealii::Function<dim>
{
public:
  explicit ScalarLambdaFunction(Fn fn_in) : dealii::Function<dim>(1), fn(std::move(fn_in))
  {
  }

  double
  value(dealii::Point<dim> const & p, unsigned int const = 0) const override
  {
    return fn(p, this->get_time());
  }

private:
  Fn fn;
};

Structure::Preconditioner
parse_preconditioner(std::string const & s)
{
  if(s == "None")
    return Structure::Preconditioner::None;
  if(s == "PointJacobi")
    return Structure::Preconditioner::PointJacobi;
  if(s == "AdditiveSchwarz")
    return Structure::Preconditioner::AdditiveSchwarz;
  if(s == "AMG")
    return Structure::Preconditioner::AMG;
  if(s == "Multigrid")
    return Structure::Preconditioner::Multigrid;
  AssertThrow(false, dealii::ExcMessage("Unknown preconditioner: " + s));
  return Structure::Preconditioner::PointJacobi;
}

MultigridType
parse_mg_type(std::string const & s)
{
  if(s == "hMG")
    return MultigridType::hMG;
  if(s == "pMG")
    return MultigridType::pMG;
  if(s == "hpMG")
    return MultigridType::hpMG;
  if(s == "phMG")
    return MultigridType::phMG;
  AssertThrow(false, dealii::ExcMessage("Unknown MultigridType: " + s));
  return MultigridType::hpMG;
}

Structure::StressDivergenceRecovery
parse_divpe(std::string const & s)
{
  if(s == "ProjectedC0" or s == "proj")
    return Structure::StressDivergenceRecovery::ProjectedC0;
  if(s == "CellHessian" or s == "cell")
    return Structure::StressDivergenceRecovery::CellHessian;
  if(s == "Distributional" or s == "dist")
    return Structure::StressDivergenceRecovery::Distributional;
  AssertThrow(false, dealii::ExcMessage("Unknown StressDivergenceRecovery: " + s));
  return Structure::StressDivergenceRecovery::ProjectedC0;
}

std::string
divpe_short_name(Structure::StressDivergenceRecovery const r)
{
  if(r == Structure::StressDivergenceRecovery::CellHessian)
    return "cell";
  if(r == Structure::StressDivergenceRecovery::Distributional)
    return "dist";
  return "proj";
}

template<int dim>
struct AnalyticalStretch
{
  double mu    = 4.0;
  double rho0  = 1.0;
  double amp   = 0.25;
  double omega = 2.0;

  void
  s_vals(double const t, double & s, double & ds, double & dds) const
  {
    s   = amp * std::sin(omega * t);
    ds  = amp * omega * std::cos(omega * t);
    dds = -amp * omega * omega * std::sin(omega * t);
  }

  dealii::Tensor<2, dim>
  F(dealii::Point<dim> const &, double const t) const
  {
    double s, ds, dds;
    s_vals(t, s, ds, dds);
    dealii::Tensor<2, dim> res;
    if constexpr(dim == 2)
    {
      res[0][0] = std::exp(s);
      res[1][1] = std::exp(-s);
    }
    else
    {
      res[0][0] = std::exp(s);
      res[1][1] = std::exp(-0.5 * s);
      res[2][2] = std::exp(-0.5 * s);
    }
    return res;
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
    dealii::Tensor<2, dim> const Fv = F(X, t);
    dealii::Tensor<2, dim> const H  = Structure::compute_cofactor<dim, double>(Fv);
    return (mu * Fv - p(X, t) * H) * N;
  }
};

template<int dim>
struct AnalyticalMMS
{
  double mu         = 4.0;
  double rho0       = 1.0;
  double amp        = 0.12;
  double omega      = 2.0;
  bool   paper_mode = true;

  void
  A_vals(double const t, double & A, double & dA, double & ddA) const
  {
    A   = amp * std::sin(omega * t);
    dA  = amp * omega * std::cos(omega * t);
    ddA = -amp * omega * omega * std::sin(omega * t);
  }

  dealii::Tensor<1, dim>
  u(dealii::Point<dim> const & X, double const t) const
  {
    double A, dA, ddA;
    A_vals(t, A, dA, ddA);
    double const           pi  = dealii::numbers::PI;
    double const           xi1 = X[0] + A * std::sin(pi * X[1]);
    double const           xi2 = X[1] + A * std::sin(pi * xi1);
    dealii::Tensor<1, dim> res;
    res[0] = xi1 - X[0];
    res[1] = xi2 - X[1];
    if constexpr(dim == 3)
    {
      double const xi3 = X[2] + A * std::sin(pi * xi2);
      res[2]           = xi3 - X[2];
    }
    return res;
  }

  dealii::Tensor<1, dim>
  v(dealii::Point<dim> const & X, double const t) const
  {
    double A, dA, ddA;
    A_vals(t, A, dA, ddA);
    double const           pi   = dealii::numbers::PI;
    double const           sX2  = std::sin(pi * X[1]);
    double const           xi1  = X[0] + A * sX2;
    double const           dxi1 = dA * sX2;
    double const           sxi1 = std::sin(pi * xi1);
    double const           cxi1 = std::cos(pi * xi1);
    double const           xi2  = X[1] + A * sxi1;
    double const           dxi2 = dA * sxi1 + A * pi * cxi1 * dxi1;
    dealii::Tensor<1, dim> res;
    res[0] = dxi1;
    res[1] = dxi2;
    if constexpr(dim == 3)
      res[2] = dA * std::sin(pi * xi2) + A * pi * std::cos(pi * xi2) * dxi2;
    return res;
  }

  dealii::Tensor<1, dim>
  a(dealii::Point<dim> const & X, double const t) const
  {
    double A, dA, ddA;
    A_vals(t, A, dA, ddA);
    double const pi    = dealii::numbers::PI;
    double const sX2   = std::sin(pi * X[1]);
    double const xi1   = X[0] + A * sX2;
    double const dxi1  = dA * sX2;
    double const ddxi1 = ddA * sX2;
    double const sxi1  = std::sin(pi * xi1);
    double const cxi1  = std::cos(pi * xi1);
    double const xi2   = X[1] + A * sxi1;
    double const dxi2  = dA * sxi1 + A * pi * cxi1 * dxi1;
    double const ddxi2 = ddA * sxi1 + 2.0 * dA * pi * cxi1 * dxi1 +
                         A * (-pi * pi * sxi1 * dxi1 * dxi1 + pi * cxi1 * ddxi1);
    dealii::Tensor<1, dim> res;
    res[0] = ddxi1;
    res[1] = ddxi2;
    if constexpr(dim == 3)
    {
      double const sxi2 = std::sin(pi * xi2);
      double const cxi2 = std::cos(pi * xi2);
      res[2]            = ddA * sxi2 + 2.0 * dA * pi * cxi2 * dxi2 +
               A * (-pi * pi * sxi2 * dxi2 * dxi2 + pi * cxi2 * ddxi2);
    }
    return res;
  }

  dealii::Tensor<2, dim>
  F(dealii::Point<dim> const & X, double const t) const
  {
    double A, dA, ddA;
    A_vals(t, A, dA, ddA);
    double const           pi  = dealii::numbers::PI;
    double const           xi1 = X[0] + A * std::sin(pi * X[1]);
    double const           g1  = pi * A * std::cos(pi * X[1]);
    double const           g2  = pi * A * std::cos(pi * xi1);
    dealii::Tensor<2, dim> res;
    res[0][0] = 1.0;
    res[0][1] = g1;
    res[1][0] = g2;
    res[1][1] = 1.0 + g1 * g2;
    if constexpr(dim == 3)
    {
      double const xi2 = X[1] + A * std::sin(pi * xi1);
      double const g3  = pi * A * std::cos(pi * xi2);
      res[2][0]        = g3 * g2;
      res[2][1]        = g3 * (1.0 + g1 * g2);
      res[2][2]        = 1.0;
    }
    return res;
  }

  double
  p(dealii::Point<dim> const & X, double const t) const
  {
    double const pi = dealii::numbers::PI;
    if(not paper_mode)
    {
      double val = std::cos(pi * X[0]) * std::cos(pi * X[1]);
      if constexpr(dim == 3)
        val *= std::cos(pi * X[2]);
      return mu + 0.5 * mu * val * std::cos(omega * t);
    }
    double val = std::cos(pi * X[0]) * std::sin(pi * X[1]);
    if constexpr(dim == 3)
      val *= std::cos(pi * X[2]);
    return mu + val * std::cos(omega * t);
  }

  dealii::Tensor<1, dim>
  grad_p(dealii::Point<dim> const & X, double const t) const
  {
    double const           pi = dealii::numbers::PI;
    dealii::Tensor<1, dim> gp;
    if(not paper_mode)
    {
      double const ct = 0.5 * mu * std::cos(omega * t);
      if constexpr(dim == 2)
      {
        gp[0] = -pi * ct * std::sin(pi * X[0]) * std::cos(pi * X[1]);
        gp[1] = -pi * ct * std::cos(pi * X[0]) * std::sin(pi * X[1]);
      }
      else
      {
        gp[0] = -pi * ct * std::sin(pi * X[0]) * std::cos(pi * X[1]) * std::cos(pi * X[2]);
        gp[1] = -pi * ct * std::cos(pi * X[0]) * std::sin(pi * X[1]) * std::cos(pi * X[2]);
        gp[2] = -pi * ct * std::cos(pi * X[0]) * std::cos(pi * X[1]) * std::sin(pi * X[2]);
      }
      return gp;
    }
    double const ct = std::cos(omega * t);
    if constexpr(dim == 2)
    {
      gp[0] = -pi * ct * std::sin(pi * X[0]) * std::sin(pi * X[1]);
      gp[1] = pi * ct * std::cos(pi * X[0]) * std::cos(pi * X[1]);
    }
    else
    {
      gp[0] = -pi * ct * std::sin(pi * X[0]) * std::sin(pi * X[1]) * std::cos(pi * X[2]);
      gp[1] = pi * ct * std::cos(pi * X[0]) * std::cos(pi * X[1]) * std::cos(pi * X[2]);
      gp[2] = -pi * ct * std::cos(pi * X[0]) * std::sin(pi * X[1]) * std::sin(pi * X[2]);
    }
    return gp;
  }

  dealii::Tensor<1, dim>
  f0(dealii::Point<dim> const & X, double const t) const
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
    double const xi2_x  = pi * A * cxi1;
    double const xi2_y  = 1.0 + xi2_x * xi1_y;
    double const xi2_xx = -A * pi * pi * sxi1;
    double const xi2_yy = A * (-pi * pi * sxi1 * xi1_y * xi1_y + pi * cxi1 * xi1_yy);

    dealii::Tensor<1, dim> lap_u;
    lap_u[0] = xi1_yy;
    lap_u[1] = xi2_xx + xi2_yy;
    if constexpr(dim == 3)
    {
      double const xi2    = X[1] + A * sxi1;
      double const sxi2   = std::sin(pi * xi2);
      double const cxi2   = std::cos(pi * xi2);
      double const xi3_xx = A * (-pi * pi * sxi2 * xi2_x * xi2_x + pi * cxi2 * xi2_xx);
      double const xi3_yy = A * (-pi * pi * sxi2 * xi2_y * xi2_y + pi * cxi2 * xi2_yy);
      lap_u[2]            = xi3_xx + xi3_yy;
    }

    dealii::Tensor<2, dim> const H = Structure::compute_cofactor<dim, double>(F(X, t));
    return rho0 * a(X, t) - mu * lap_u + H * grad_p(X, t);
  }

  dealii::Tensor<1, dim>
  traction(dealii::Point<dim> const & X, dealii::Tensor<1, dim> const & N, double const t) const
  {
    dealii::Tensor<2, dim> const Fv = F(X, t);
    dealii::Tensor<2, dim> const H  = Structure::compute_cofactor<dim, double>(Fv);
    return (mu * Fv - p(X, t) * H) * N;
  }
};

struct StudySummary
{
  std::string        status          = "OK";
  double             err_u_L2        = 0.0;
  double             err_v_L2        = 0.0;
  double             err_p_L2        = 0.0;
  double             err_p_Linf      = 0.0;
  double             err_p_bdry_Linf = 0.0;
  double             err_tr_L2       = 0.0;
  double             err_J_L2        = 0.0;
  double             err_J_Linf      = 0.0;
  double             err_divV_L2     = 0.0;
  double             tip_uy          = 0.0;
  double             ang_mom_drift   = 0.0; // |L(T) - L(0)| / |L(0)|, disk only
  double             energy_drift    = 0.0; // (E(T) - E(0)) / E(0), disk only
  double             avg_newton_it   = 0.0;
  double             avg_mom_it      = 0.0;
  double             avg_ppe_it      = 0.0;
  double             setup_wall_s    = 0.0;
  double             solve_wall_s    = 0.0;
  double             peak_rss_mb     = 0.0;
  unsigned long long n_dofs_u        = 0;
  unsigned long long n_dofs_p        = 0;
};

template<int dim>
double
compute_boundary_traction_l2_error(
  dealii::Mapping<dim> const &                                                  mapping,
  dealii::DoFHandler<dim> const &                                               dof_u,
  dealii::DoFHandler<dim> const &                                               dof_p,
  dealii::LinearAlgebra::distributed::Vector<double> const &                    u,
  dealii::LinearAlgebra::distributed::Vector<double> const &                    p,
  double const                                                                  mu,
  std::function<dealii::Tensor<1, dim>(dealii::Point<dim> const &,
                                       dealii::Tensor<1, dim> const &)> const & exact_tr,
  bool const                                                                    dirichlet_only,
  std::set<dealii::types::boundary_id> const &                                  dirichlet_bids,
  MPI_Comm const &                                                              mpi_comm)
{
  u.update_ghost_values();
  p.update_ghost_values();

  dealii::QGauss<dim - 1>   fquad(dof_u.get_fe().degree + 2);
  dealii::FEFaceValues<dim> fvu(mapping,
                                dof_u.get_fe(),
                                fquad,
                                dealii::update_gradients | dealii::update_quadrature_points |
                                  dealii::update_normal_vectors | dealii::update_JxW_values);
  dealii::FEFaceValues<dim> fvp(mapping, dof_p.get_fe(), fquad, dealii::update_values);

  dealii::FEValuesExtractors::Vector const disp(0);

  double local_sq = 0.0;
  auto   cell_u   = dof_u.begin_active();
  auto   cell_p   = dof_p.begin_active();
  for(; cell_u != dof_u.end(); ++cell_u, ++cell_p)
  {
    if(not cell_u->is_locally_owned())
      continue;
    for(auto const f : cell_u->face_indices())
    {
      if(not cell_u->face(f)->at_boundary())
        continue;
      if(dirichlet_only and
         dirichlet_bids.find(cell_u->face(f)->boundary_id()) == dirichlet_bids.end())
        continue;

      fvu.reinit(cell_u, f);
      fvp.reinit(cell_p, f);

      std::vector<dealii::Tensor<2, dim>> grad_u(fquad.size());
      std::vector<double>                 p_vals(fquad.size());
      fvu[disp].get_function_gradients(u, grad_u);
      fvp.get_function_values(p, p_vals);

      for(unsigned int q = 0; q < fquad.size(); ++q)
      {
        dealii::Tensor<2, dim> F = grad_u[q];
        for(unsigned int d = 0; d < dim; ++d)
          F[d][d] += 1.0;
        dealii::Tensor<2, dim> const H    = Structure::compute_cofactor<dim, double>(F);
        dealii::Tensor<1, dim> const N    = fvu.normal_vector(q);
        dealii::Tensor<1, dim> const tr_h = (mu * F - p_vals[q] * H) * N;
        dealii::Tensor<1, dim> const diff = tr_h - exact_tr(fvu.quadrature_point(q), N);
        local_sq += diff.norm_square() * fvu.JxW(q);
      }
    }
  }
  return std::sqrt(dealii::Utilities::MPI::sum(local_sq, mpi_comm));
}

/*
 * Means of u_x, V_x and p over the Robin face (boundary id) of the 2D block,
 * per reference length: support displacement, velocity and pressure histories.
 */
template<typename VecU, typename VecP>
std::array<double, 3>
robin_face_means_2d(dealii::Mapping<2> const &      mapping,
                    dealii::DoFHandler<2> const &   dof_u,
                    VecU const &                    u,
                    VecU const &                    v,
                    unsigned int const              u_comp,
                    dealii::DoFHandler<2> const &   dof_p,
                    VecP const &                    p,
                    unsigned int const              p_comp,
                    dealii::types::boundary_id const bid,
                    MPI_Comm const &                mpi_comm)
{
  dealii::QGauss<1>       fquad(dof_u.get_fe().degree + 2);
  dealii::FEFaceValues<2> fv_u(mapping, dof_u.get_fe(), fquad, dealii::update_values | dealii::update_JxW_values);
  dealii::FEFaceValues<2> fv_p(mapping, dof_p.get_fe(), fquad, dealii::update_values);
  dealii::FEValuesExtractors::Scalar const ex_u(u_comp), ex_p(p_comp);
  std::vector<double> uq(fquad.size()), vq(fquad.size()), pq(fquad.size());
  double loc[4] = {0.0, 0.0, 0.0, 0.0};
  auto cell_p = dof_p.begin_active();
  for(auto const & cell : dof_u.active_cell_iterators())
  {
    if(cell->is_locally_owned())
    {
      for(auto const f : cell->face_indices())
      {
        if(not cell->face(f)->at_boundary() or cell->face(f)->boundary_id() != bid)
          continue;
        fv_u.reinit(cell, f);
        fv_p.reinit(cell_p, f);
        fv_u[ex_u].get_function_values(u, uq);
        fv_u[ex_u].get_function_values(v, vq);
        fv_p[ex_p].get_function_values(p, pq);
        for(unsigned int q = 0; q < fquad.size(); ++q)
        {
          loc[0] += uq[q] * fv_u.JxW(q);
          loc[1] += vq[q] * fv_u.JxW(q);
          loc[2] += pq[q] * fv_u.JxW(q);
          loc[3] += fv_u.JxW(q);
        }
      }
    }
    ++cell_p;
  }
  double glob[4];
  dealii::Utilities::MPI::sum(dealii::ArrayView<double const>(loc, 4), mpi_comm, dealii::ArrayView<double>(glob, 4));
  if(glob[3] <= 0.0)
    return {0.0, 0.0, 0.0};
  return {glob[0] / glob[3], glob[1] / glob[3], glob[2] / glob[3]};
}

double
evaluate_point_uy_2d(dealii::Mapping<2> const &                                 mapping,
                     dealii::DoFHandler<2> const &                              dof_u,
                     dealii::LinearAlgebra::distributed::Vector<double> const & u,
                     dealii::Point<2> const &                                   target_pt,
                     MPI_Comm const &                                           mpi_comm)
{
  u.update_ghost_values();
  double       local_val   = 0.0;
  unsigned int local_found = 0;

  for(auto const & cell : dof_u.active_cell_iterators())
  {
    if(not cell->is_locally_owned())
      continue;
    for(auto const v : cell->vertex_indices())
    {
      if(cell->vertex(v).distance(target_pt) < 1.e-10)
      {
        local_val   = u[cell->vertex_dof_index(v, 1)];
        local_found = 1;
        break;
      }
    }
    if(local_found > 0)
      break;
  }

  unsigned int const total_found = dealii::Utilities::MPI::sum(local_found, mpi_comm);
  if(total_found > 0)
  {
    double const sum_val = dealii::Utilities::MPI::sum(local_val, mpi_comm);
    return std::abs(sum_val / static_cast<double>(total_found));
  }

  (void)mapping;
  return 0.0;
}

/*
 * Quadrature-point field export (2D, one MPI process) for direct comparisons
 * between solvers on the same mesh and mapping. Columns:
 * kind (0 = cell, 1 = face on boundary id face_bid), X, Y, weight, normal,
 * displacement, deformation gradient, and pressure.
 */
template<typename VectorType>
void
write_field_export_2d(std::string const &           path,
                      dealii::Mapping<2> const &    mapping,
                      dealii::DoFHandler<2> const & dof_u,
                      unsigned int const            u_first_component,
                      VectorType const &            u,
                      dealii::DoFHandler<2> const & dof_p,
                      unsigned int const            p_component,
                      VectorType const &            p,
                      int const                     face_bid,
                      unsigned int const            n_q_points_1d)
{
  std::filesystem::create_directories(std::filesystem::path(path).parent_path());
  std::ofstream out(path);
  out << "kind,X,Y,w,NX,NY,ux,uy,F00,F01,F10,F11,p\n";
  out << std::scientific << std::setprecision(16);

  dealii::FEValuesExtractors::Vector const disp(u_first_component);
  dealii::FEValuesExtractors::Scalar const pres(p_component);
  dealii::QGauss<2> const                  quad(n_q_points_1d);
  dealii::QGauss<1> const                  fquad(n_q_points_1d);
  dealii::UpdateFlags const                flags = dealii::update_values | dealii::update_gradients |
                                    dealii::update_quadrature_points |
                                    dealii::update_JxW_values;
  dealii::FEValues<2>     fv_u(mapping, dof_u.get_fe(), quad, flags);
  dealii::FEValues<2>     fv_p(mapping, dof_p.get_fe(), quad, flags);
  dealii::FEFaceValues<2> ff_u(mapping, dof_u.get_fe(), fquad, flags | dealii::update_normal_vectors);
  dealii::FEFaceValues<2> ff_p(mapping, dof_p.get_fe(), fquad, flags);

  auto write_row = [&](int const                    kind,
                       dealii::Point<2> const &     X,
                       double const                 w,
                       dealii::Tensor<1, 2> const & N,
                       dealii::Tensor<1, 2> const & uq,
                       dealii::Tensor<2, 2> const & gu,
                       double const                 pq) {
    out << kind << "," << X[0] << "," << X[1] << "," << w << "," << N[0] << "," << N[1] << ","
        << uq[0] << "," << uq[1] << "," << 1.0 + gu[0][0] << "," << gu[0][1] << "," << gu[1][0]
        << "," << 1.0 + gu[1][1] << "," << pq << "\n";
  };

  for(auto const & cell : dof_u.active_cell_iterators())
  {
    if(not cell->is_locally_owned())
      continue;
    auto const cell_p = cell->as_dof_handler_iterator(dof_p);
    fv_u.reinit(cell);
    fv_p.reinit(cell_p);
    std::vector<dealii::Tensor<1, 2>> uq(quad.size());
    std::vector<dealii::Tensor<2, 2>> gu(quad.size());
    std::vector<double>               pq(quad.size());
    fv_u[disp].get_function_values(u, uq);
    fv_u[disp].get_function_gradients(u, gu);
    fv_p[pres].get_function_values(p, pq);
    for(unsigned int q = 0; q < quad.size(); ++q)
      write_row(0, fv_u.quadrature_point(q), fv_u.JxW(q), dealii::Tensor<1, 2>(), uq[q], gu[q], pq[q]);

    if(face_bid < 0)
      continue;
    for(auto const f : cell->face_indices())
    {
      if(not cell->face(f)->at_boundary() or
         cell->face(f)->boundary_id() != static_cast<dealii::types::boundary_id>(face_bid))
        continue;
      ff_u.reinit(cell, f);
      ff_p.reinit(cell_p, f);
      std::vector<dealii::Tensor<1, 2>> fuq(fquad.size());
      std::vector<dealii::Tensor<2, 2>> fgu(fquad.size());
      std::vector<double>               fpq(fquad.size());
      ff_u[disp].get_function_values(u, fuq);
      ff_u[disp].get_function_gradients(u, fgu);
      ff_p[pres].get_function_values(p, fpq);
      for(unsigned int q = 0; q < fquad.size(); ++q)
        write_row(1, ff_u.quadrature_point(q), ff_u.JxW(q), ff_u.normal_vector(q), fuq[q], fgu[q], fpq[q]);
    }
  }
}

/*
 * Angular momentum L = int rho0 (x x v) dX (x = X + u) and total energy
 * E = int 0.5 rho0 |v|^2 + 0.5 mu (|F|^2 - 2) dX of an incompressible
 * Neo-Hookean body in 2D; u and v live on the same DoFHandler.
 */
template<typename VectorType>
std::pair<double, double>
compute_angular_momentum_and_energy_2d(dealii::Mapping<2> const &    mapping,
                                       dealii::DoFHandler<2> const & dof_u,
                                       unsigned int const            u_first_component,
                                       VectorType const &            u,
                                       VectorType const &            v,
                                       double const                  rho0,
                                       double const                  mu,
                                       unsigned int const            n_q_points_1d,
                                       MPI_Comm const &              mpi_comm)
{
  dealii::FEValuesExtractors::Vector const disp(u_first_component);
  dealii::QGauss<2> const                  quad(n_q_points_1d);
  dealii::FEValues<2>                      fv(mapping,
                         dof_u.get_fe(),
                         quad,
                         dealii::update_values | dealii::update_gradients |
                           dealii::update_quadrature_points | dealii::update_JxW_values);
  double L = 0.0, E = 0.0;
  for(auto const & cell : dof_u.active_cell_iterators())
  {
    if(not cell->is_locally_owned())
      continue;
    fv.reinit(cell);
    std::vector<dealii::Tensor<1, 2>> uq(quad.size()), vq(quad.size());
    std::vector<dealii::Tensor<2, 2>> gu(quad.size());
    fv[disp].get_function_values(u, uq);
    fv[disp].get_function_values(v, vq);
    fv[disp].get_function_gradients(u, gu);
    for(unsigned int q = 0; q < quad.size(); ++q)
    {
      dealii::Point<2> const X = fv.quadrature_point(q);
      double const           x0 = X[0] + uq[q][0], x1 = X[1] + uq[q][1];
      dealii::Tensor<2, 2>   F  = gu[q];
      F[0][0] += 1.0;
      F[1][1] += 1.0;
      L += rho0 * (x0 * vq[q][1] - x1 * vq[q][0]) * fv.JxW(q);
      E += (0.5 * rho0 * vq[q].norm_square() + 0.5 * mu * (F.norm_square() - 2.0)) * fv.JxW(q);
    }
  }
  return {dealii::Utilities::MPI::sum(L, mpi_comm), dealii::Utilities::MPI::sum(E, mpi_comm)};
}

void
write_split_vtu_2d(std::string const &                                        vtu_dir,
                   unsigned int const                                         step,
                   dealii::Mapping<2> const &                                 mapping,
                   dealii::DoFHandler<2> const &                              dof_u,
                   dealii::DoFHandler<2> const &                              dof_p,
                   dealii::LinearAlgebra::distributed::Vector<double> const & u,
                   dealii::LinearAlgebra::distributed::Vector<double> const & v,
                   dealii::LinearAlgebra::distributed::Vector<double> const & p,
                   dealii::LinearAlgebra::distributed::Vector<double> const & p_star,
                   MPI_Comm const &                                           mpi_comm)
{
  u.update_ghost_values();
  v.update_ghost_values();
  p.update_ghost_values();
  p_star.update_ghost_values();

  std::filesystem::create_directories(vtu_dir);

  dealii::LinearAlgebra::distributed::Vector<double> dp(p);
  dp -= p_star;
  dp.update_ghost_values();

  // Write pressure fields on dof_p and kinematic fields on dof_u.
  {
    dealii::DataOut<2> data_out_p;
    data_out_p.attach_dof_handler(dof_p);
    data_out_p.add_data_vector(p, "pressure");
    data_out_p.add_data_vector(dp, "p_minus_p_star");
    data_out_p.build_patches(mapping, dof_p.get_fe().degree);
    data_out_p.write_vtu_with_pvtu_record(vtu_dir + "/", "robin_pressure", step, mpi_comm, 4);
  }
  {
    std::vector<std::string> u_names(2, "displacement");
    std::vector<std::string> v_names(2, "velocity");
    std::vector<dealii::DataComponentInterpretation::DataComponentInterpretation> interp(
      2, dealii::DataComponentInterpretation::component_is_part_of_vector);
    dealii::DataOut<2> data_out_u;
    data_out_u.attach_dof_handler(dof_u);
    data_out_u.add_data_vector(u, u_names, dealii::DataOut<2>::type_dof_data, interp);
    data_out_u.add_data_vector(v, v_names, dealii::DataOut<2>::type_dof_data, interp);
    data_out_u.build_patches(mapping, dof_u.get_fe().degree);
    data_out_u.write_vtu_with_pvtu_record(vtu_dir + "/", "robin_kinematics", step, mpi_comm, 4);
  }
}

void
export_robin_modal_matrix(std::string const &                                        csv_path,
                          Structure::OperatorConsistentSplitting<2, double> &        split_op,
                          dealii::LinearAlgebra::distributed::Vector<double> const & u_eq,
                          dealii::LinearAlgebra::distributed::Vector<double> const & v_eq,
                          dealii::LinearAlgebra::distributed::Vector<double> const & p_eq,
                          double const                                               dt,
                          double const                                               t_eval,
                          double const                                               c1,
                          double const                                               c0,
                          double const                                               eps_fd,
                          unsigned int const                                         n_passes)
{
  using Vec = dealii::LinearAlgebra::distributed::Vector<double>;

  unsigned int const nu = u_eq.size();
  unsigned int const np = p_eq.size();
  unsigned int const N  = 4 * nu + 2 * np;

  auto pack_state = [&](Vec const & u0,
                        Vec const & u1,
                        Vec const & v0,
                        Vec const & v1,
                        Vec const & p0,
                        Vec const & p1) {
    std::vector<double> s(N, 0.0);
    for(unsigned int i = 0; i < nu; ++i)
    {
      s[i]          = u0[i];
      s[nu + i]     = u1[i];
      s[2 * nu + i] = v0[i];
      s[3 * nu + i] = v1[i];
    }
    for(unsigned int i = 0; i < np; ++i)
    {
      s[4 * nu + i]      = p0[i];
      s[4 * nu + np + i] = p1[i];
    }
    return s;
  };

  auto unpack_and_step = [&](std::vector<double> const & s) {
    Vec u0(u_eq), u1(u_eq), v0(v_eq), v1(v_eq), p0(p_eq), p1(p_eq);
    for(unsigned int i = 0; i < nu; ++i)
    {
      u0[i] = s[i];
      u1[i] = s[nu + i];
      v0[i] = s[2 * nu + i];
      v1[i] = s[3 * nu + i];
    }
    for(unsigned int i = 0; i < np; ++i)
    {
      p0[i] = s[4 * nu + i];
      p1[i] = s[4 * nu + np + i];
    }

    double const gamma0 = 1.5;
    Vec          u_star(u_eq), p_star(p_eq), u_hist(u_eq), v_hist(v_eq);
    u_star.equ(2.0, u0);
    u_star.add(-1.0, u1);
    p_star.equ(2.0, p0);
    p_star.add(-1.0, p1);
    u_hist.equ(-2.0 / dt, u0);
    u_hist.add(0.5 / dt, u1);
    v_hist.equ(-2.0 / dt, v0);
    v_hist.add(0.5 / dt, v1);

    Vec u_np(u_star);
    split_op.solve_momentum_step(u_np, u_star, p_star, u_hist, v_hist, gamma0, dt, t_eval, true);

    Vec v_np(u_eq);
    v_np.equ(gamma0 / dt, u_np);
    v_np.add(1.0, u_hist);

    Vec acc_np(u_eq);
    acc_np.equ(gamma0 / dt, v_np);
    acc_np.add(1.0, v_hist);

    Vec p_np(p_star);
    split_op.solve_pressure_step(p_np, u_np, v_np, acc_np, dt, t_eval, c1, c0, true);

    // Further momentum-PPE passes at the same time level (as in
    // TimeIntBDFConsistentSplitting with splitting_subiterations > 1): the BDF
    // histories stay fixed and only p^* <- p^{n+1,(m)} changes. This is the
    // one-step map of the multi-pass scheme, not a power of the one-pass map.
    Vec p_used_last(p_star);
    for(unsigned int m = 1; m < n_passes; ++m)
    {
      Vec p_it(p_np);
      p_used_last = p_np;
      split_op.solve_momentum_step(u_np, u_star, p_it, u_hist, v_hist, gamma0, dt, t_eval, false);
      v_np.equ(gamma0 / dt, u_np);
      v_np.add(1.0, u_hist);
      acc_np.equ(gamma0 / dt, v_np);
      acc_np.add(1.0, v_hist);
      split_op.solve_pressure_step(p_np, u_np, v_np, acc_np, dt, t_eval, c1, c0, false);
    }
    split_op.apply_pressure_increment_correction(u_np, p_np, p_used_last, gamma0, dt, t_eval);
    v_np.equ(gamma0 / dt, u_np);
    v_np.add(1.0, u_hist);

    return pack_state(u_np, u0, v_np, v0, p_np, p0);
  };

  std::vector<double> const s_base   = pack_state(u_eq, u_eq, v_eq, v_eq, p_eq, p_eq);
  std::vector<double> const out_base = unpack_and_step(s_base);

  std::vector<std::vector<double>> Phi(N, std::vector<double>(N, 0.0));
  for(unsigned int j = 0; j < N; ++j)
  {
    std::vector<double> s_pert = s_base;
    s_pert[j] += eps_fd;
    std::vector<double> const out_pert = unpack_and_step(s_pert);
    for(unsigned int i = 0; i < N; ++i)
      Phi[i][j] = (out_pert[i] - out_base[i]) / eps_fd;
  }

  std::filesystem::create_directories(std::filesystem::path(csv_path).parent_path());

  // Companion file with the support point (and component) of every displacement
  // and pressure unknown, to locate eigenvectors (e.g. the pressure along the
  // Robin face).
  {
    std::ofstream                 out_dofs(csv_path + ".dofs.csv");
    dealii::MappingQ<2>           mapping_q1(1);
    auto const &                  dof_u = split_op.get_dof_handler_displacement();
    auto const &                  dof_p = split_op.get_dof_handler_pressure();
    std::vector<dealii::Point<2>> pts_u(dof_u.n_dofs()), pts_p(dof_p.n_dofs());
    std::vector<int>              comp_u(dof_u.n_dofs(), -1);
    {
      auto const m_u = dealii::DoFTools::map_dofs_to_support_points(mapping_q1, dof_u);
      for(auto const & [i, pt] : m_u)
        pts_u[i] = pt;
      auto const m_p = dealii::DoFTools::map_dofs_to_support_points(mapping_q1, dof_p);
      for(auto const & [i, pt] : m_p)
        pts_p[i] = pt;
      std::vector<dealii::types::global_dof_index> idx(dof_u.get_fe().n_dofs_per_cell());
      for(auto const & cell : dof_u.active_cell_iterators())
      {
        cell->get_dof_indices(idx);
        for(unsigned int i = 0; i < idx.size(); ++i)
          comp_u[idx[i]] = dof_u.get_fe().system_to_component_index(i).first;
      }
    }
    out_dofs << "field,index,component,x,y\n";
    for(unsigned int i = 0; i < nu; ++i)
      out_dofs << "u," << i << "," << comp_u[i] << "," << pts_u[i][0] << "," << pts_u[i][1] << "\n";
    for(unsigned int i = 0; i < np; ++i)
      out_dofs << "p," << i << ",0," << pts_p[i][0] << "," << pts_p[i][1] << "\n";
  }

  // Binary NumPy output for large matrices (path ending in .npy).
  if(csv_path.size() > 4 and csv_path.substr(csv_path.size() - 4) == ".npy")
  {
    std::ofstream bin(csv_path, std::ios::binary);
    std::string   header = "{'descr': '<f8', 'fortran_order': False, 'shape': (" +
                         std::to_string(N) + ", " + std::to_string(N) + "), }";
    std::size_t const total = 10 + header.size() + 1;
    header += std::string((64 - total % 64) % 64, ' ') + "\n";
    std::uint16_t const hlen = static_cast<std::uint16_t>(header.size());
    bin.write("\x93NUMPY\x01\x00", 8);
    char const hl[2] = {static_cast<char>(hlen & 0xff), static_cast<char>(hlen >> 8)};
    bin.write(hl, 2);
    bin.write(header.data(), header.size());
    for(unsigned int i = 0; i < N; ++i)
      bin.write(reinterpret_cast<char const *>(Phi[i].data()), N * sizeof(double));
    std::ofstream info(csv_path + ".info");
    info << "nu=" << nu << " np=" << np << " N=" << N << " passes=" << n_passes << "\n";
    return;
  }

  std::ofstream out(csv_path);
  out << std::scientific << std::setprecision(10);
  out << "# nu=" << nu << " np=" << np << " N=" << N << " passes=" << n_passes << "\n";
  for(unsigned int i = 0; i < N; ++i)
  {
    for(unsigned int j = 0; j < N; ++j)
      out << (j > 0 ? "," : "") << Phi[i][j];
    out << "\n";
  }
}

/*
 * Serial monolithic mixed [Q_{k_u}]^2 x Q_{k_p} BDF1/BDF2 saddle-point Newton
 * solver using SparseDirectUMFPACK for the 2D cantilever beam and the 2D Robin
 * unit block.
 */
StudySummary
run_monolithic_mixed_2d(PTree const & pt, MPI_Comm const & mpi_comm)
{
  AssertThrow(dealii::Utilities::MPI::n_mpi_processes(mpi_comm) == 1,
              dealii::ExcMessage("Monolithic mixed UMFPACK reference requires 1 MPI process."));

  std::string const  case_name   = pt.get<std::string>("Case");
  unsigned int const deg_u       = pt.get<unsigned int>("Degree", 2);
  std::string const  p_deg_str   = pt.get<std::string>("PressureDegree", "MixedOrder");
  unsigned int const deg_p       = (p_deg_str == "EqualOrder") ? deg_u : std::max(1u, deg_u - 1);
  unsigned int const n_ref       = pt.get<unsigned int>("RefineSpace", 2);
  unsigned int const bdf_order   = pt.get<unsigned int>("BDFOrder", 2);
  bool const         low_start   = pt.get<bool>("StartWithLowOrder", true);
  double const       dt          = pt.get<double>("TimeStepSize", 0.02);
  double const       t_end       = pt.get<double>("EndTime", 3.0);
  double const       mu          = pt.get<double>("Mu", case_name == "robin_block" ? 1.0 : 4.0);
  double const       rho0        = pt.get<double>("Rho0", 1.0);
  double const       d0          = pt.get<double>("WeakDamping", 0.0);
  // Optional zero-consistency augmented-Lagrangian stress alpha mu (J - 1) H,
  // as in the splitting momentum step; 0 gives the plain Taylor-Hood reference.
  double const       alpha_aug_mono =
    pt.get<double>("MonolithicAugmentedLagrangianFactor", 0.0);
  double const       beam_load_y = pt.get<double>("BeamLoadY", -0.15);
  double const       beam_t_ramp = pt.get<double>("BeamRampTime", 0.5);
  double const       robin_k     = pt.get<double>("RobinSpring", 2.0);
  double const       robin_c     = pt.get<double>("RobinDashpot", 2.0);
  double const       robin_p_ext = pt.get<double>("RobinExteriorPressure", -0.5);
  double const       robin_ramp  = pt.get<double>("RobinRampTime", 1.0);
  double const       omega       = pt.get<double>("Omega", 1.0);
  std::string const  ts_csv      = pt.get<std::string>("TimeSeriesCSV", "");
  std::string const  field_csv   = pt.get<std::string>("FieldExportCSV", "");
  double const       newton_abs  = pt.get<double>("NewtonAbsTol", 1.e-11);
  double const       newton_rel  = pt.get<double>("NewtonRelTol", 1.e-9);

  // Time integrator: "BDF" (BDFOrder, displacement constraint J - 1 = 0 at t_{n+1}) or
  // first-order "GeneralizedAlpha" on (u, v, p) following Liu, Marsden & Tao (2019):
  // u' = v, rho0 v' = Div P + b at t_{n+alpha_f}/t_{n+alpha_m}, with the velocity-form
  // constraint H : Grad V = 0 at t_{n+alpha_f} ("Rate") or J(u_{n+1}) - 1 = 0 ("J").
  std::string const integrator = pt.get<std::string>("MonolithicTimeIntegrator", "BDF");
  bool const        gen_alpha  = (integrator == "GeneralizedAlpha");
  AssertThrow(gen_alpha or integrator == "BDF",
              dealii::ExcMessage("MonolithicTimeIntegrator must be BDF or GeneralizedAlpha."));
  double const      rho_inf    = pt.get<double>("RhoInf", 0.5);
  std::string const ga_constr  = pt.get<std::string>("GeneralizedAlphaConstraint", "Rate");
  bool const        rate_form  = gen_alpha and (ga_constr == "Rate");
  double const      alpha_m    = 0.5 * (3.0 - rho_inf) / (1.0 + rho_inf);
  double const      alpha_f    = 1.0 / (1.0 + rho_inf);
  double const      gamma_ga   = 0.5 + alpha_m - alpha_f;

  dealii::Timer timer_setup;
  timer_setup.restart();

  dealii::Triangulation<2> tria;
  if(case_name == "beam")
  {
    dealii::GridGenerator::subdivided_hyper_rectangle(
      tria, {4u, 1u}, dealii::Point<2>(0.0, 0.0), dealii::Point<2>(4.0, 1.0), true);
  }
  else if(case_name == "robin_block")
  {
    dealii::GridGenerator::hyper_cube(tria, 0.0, 1.0, true);
  }
  else if(case_name == "disk")
  {
    dealii::GridGenerator::hyper_ball_balanced(tria, dealii::Point<2>(), 1.0);
  }
  else
  {
    AssertThrow(false, dealii::ExcMessage("Monolithic solver supports beam, robin_block and disk."));
  }
  if(n_ref > 0)
    tria.refine_global(n_ref);

  dealii::MappingQ<2>   mapping(pt.get<unsigned int>("MappingDegree", case_name == "disk" ? 2u : 1u));
  dealii::FESystem<2>   fe(dealii::FE_Q<2>(deg_u), 2, dealii::FE_Q<2>(deg_p), 1);
  dealii::DoFHandler<2> dof_handler(tria);
  dof_handler.distribute_dofs(fe);

  dealii::FEValuesExtractors::Vector const disp(0);
  dealii::FEValuesExtractors::Scalar const pres(2);

  dealii::AffineConstraints<double> zero_constraints;
  if(case_name == "beam")
  {
    dealii::VectorTools::interpolate_boundary_values(mapping,
                                                     dof_handler,
                                                     0,
                                                     dealii::Functions::ZeroFunction<2>(3),
                                                     zero_constraints,
                                                     fe.component_mask(disp));
  }
  else if(case_name == "robin_block")
  {
    std::vector<bool> mask_x = {true, false, false};
    std::vector<bool> mask_y = {false, true, false};
    dealii::VectorTools::interpolate_boundary_values(mapping,
                                                     dof_handler,
                                                     0,
                                                     dealii::Functions::ZeroFunction<2>(3),
                                                     zero_constraints,
                                                     dealii::ComponentMask(mask_x));
    dealii::VectorTools::interpolate_boundary_values(mapping,
                                                     dof_handler,
                                                     2,
                                                     dealii::Functions::ZeroFunction<2>(3),
                                                     zero_constraints,
                                                     dealii::ComponentMask(mask_y));
  }
  zero_constraints.close();

  dealii::DynamicSparsityPattern dsp(dof_handler.n_dofs(), dof_handler.n_dofs());
  dealii::DoFTools::make_sparsity_pattern(dof_handler, dsp, zero_constraints, false);
  dealii::SparsityPattern sparsity;
  sparsity.copy_from(dsp);

  dealii::SparseMatrix<double> system_matrix(sparsity);
  unsigned int const           n_dofs = dof_handler.n_dofs();
  dealii::Vector<double>       sol_n(n_dofs), sol_nm1(n_dofs);
  dealii::Vector<double>       vel_n(n_dofs), vel_nm1(n_dofs);
  // Generalized-alpha state: u'_n (udot_n), v_n (vel_n) and v'_n (vdot_n).
  dealii::Vector<double> udot_n(n_dofs), vdot_n(n_dofs);

  // Exact rigid rotation of the unit disk (used for the initial state and errors).
  auto const disk_u = [omega](dealii::Point<2> const & X, double const t) {
    double const         c = std::cos(omega * t), s = std::sin(omega * t);
    dealii::Tensor<1, 2> r;
    r[0] = (c - 1.0) * X[0] - s * X[1];
    r[1] = s * X[0] + (c - 1.0) * X[1];
    return r;
  };
  auto const disk_v = [omega](dealii::Point<2> const & X, double const t) {
    double const         c = std::cos(omega * t), s = std::sin(omega * t);
    dealii::Tensor<1, 2> r;
    r[0] = omega * (-s * X[0] - c * X[1]);
    r[1] = omega * (c * X[0] - s * X[1]);
    return r;
  };
  auto const disk_p = [mu, rho0, omega](dealii::Point<2> const & X) {
    return mu - 0.5 * rho0 * omega * omega * (1.0 - X.norm_square());
  };

  // Initial state: rest with p = mu, or the exact disk rotation at t = 0 (nodal FE_Q values).
  {
    std::vector<dealii::Point<2>> support(n_dofs);
    dealii::DoFTools::map_dofs_to_support_points(mapping, dof_handler, support);
    std::vector<dealii::types::global_dof_index> idx(fe.n_dofs_per_cell());
    for(auto const & cell : dof_handler.active_cell_iterators())
    {
      cell->get_dof_indices(idx);
      for(unsigned int i = 0; i < fe.n_dofs_per_cell(); ++i)
      {
        unsigned int const     c = fe.system_to_component_index(i).first;
        dealii::Point<2> const X = support[idx[i]];
        if(c == 2)
          sol_n[idx[i]] = (case_name == "disk") ? disk_p(X) : mu;
        else if(case_name == "disk")
        {
          vel_n[idx[i]]  = disk_v(X, 0.0)[c];
          udot_n[idx[i]] = disk_v(X, 0.0)[c];
          vdot_n[idx[i]] = -omega * omega * X[c];
        }
      }
    }
    sol_nm1 = sol_n;
    vel_nm1 = vel_n;
  }

  // Locate tip DoF (4, 0.5) for beam, or static stretch lambda for robin_block.
  unsigned int tip_uy_dof = dealii::numbers::invalid_unsigned_int;
  if(case_name == "beam")
  {
    dealii::Point<2> const tip_pt(4.0, 0.5);
    for(auto const & cell : dof_handler.active_cell_iterators())
      for(auto const v : cell->vertex_indices())
        if(cell->vertex(v).distance(tip_pt) < 1.e-10)
          tip_uy_dof = cell->vertex_dof_index(v, 1);
  }

  double lambda_eq = 1.0;
  if(case_name == "robin_block")
  {
    for(unsigned int it = 0; it < 60; ++it)
    {
      double const f = mu * (lambda_eq - std::pow(lambda_eq, -3)) + robin_k * (lambda_eq - 1.0) +
                       robin_p_ext / lambda_eq;
      double const df = mu * (1.0 + 3.0 * std::pow(lambda_eq, -4)) + robin_k -
                        robin_p_ext / (lambda_eq * lambda_eq);
      lambda_eq -= f / df;
    }
  }

  StudySummary summary;
  summary.setup_wall_s = timer_setup.wall_time();
  summary.n_dofs_u     = 2 * dealii::DoFTools::count_dofs_per_fe_component(dof_handler)[0];
  summary.n_dofs_p     = dealii::DoFTools::count_dofs_per_fe_component(dof_handler)[2];

  std::ofstream ts_file;
  if(not ts_csv.empty())
  {
    std::filesystem::create_directories(std::filesystem::path(ts_csv).parent_path());
    ts_file.open(ts_csv);
    ts_file << "t,err_u_L2,err_p_L2,err_J_L2,tip_uy,robin_ux,robin_vx,robin_p\n";
    ts_file << std::scientific << std::setprecision(6);
  }

  dealii::QGauss<2>       quad(deg_u + 2);
  dealii::QGauss<1>       fquad(deg_u + 2);
  dealii::FEValues<2>     fe_values(mapping,
                                fe,
                                quad,
                                dealii::update_values | dealii::update_gradients |
                                  dealii::update_quadrature_points | dealii::update_JxW_values);
  dealii::FEFaceValues<2> fe_face(mapping,
                                  fe,
                                  fquad,
                                  dealii::update_values | dealii::update_gradients |
                                    dealii::update_normal_vectors | dealii::update_JxW_values);

  double L0 = 0.0, E0 = 0.0;
  if(case_name == "disk")
  {
    auto const le = compute_angular_momentum_and_energy_2d(
      mapping, dof_handler, 0, sol_n, vel_n, rho0, mu, deg_u + 2, mpi_comm);
    L0 = le.first;
    E0 = le.second;
  }

  dealii::Timer timer_solve;
  timer_solve.restart();
  unsigned int const n_steps      = static_cast<unsigned int>(std::llround(t_end / dt));
  unsigned long long total_newton = 0;

  for(unsigned int step = 1; step <= n_steps; ++step)
  {
    double const t_np = step * dt;

    // Evaluation-state maps, affine in the unknown U = (u_{n+1}, p_{n+1}):
    // u_e = cu U + u_off, v_e = cv U + v_off, a_e = ca U + a_off, p_e = cp U + p_off.
    double                 cu = 1.0, cv = 0.0, ca = 0.0, cp = 1.0, t_eval = t_np;
    dealii::Vector<double> u_off(n_dofs), v_off(n_dofs), a_off(n_dofs), p_off(n_dofs);
    dealii::Vector<double> u_hist(n_dofs);
    double const           a_c = 1.0 / (gamma_ga * dt);
    if(not gen_alpha)
    {
      unsigned int const cur_order = (bdf_order == 1 or (step == 1 and low_start)) ? 1u : 2u;
      double const       gamma0    = (cur_order == 1u) ? 1.0 : 1.5;
      double const       alpha0    = (cur_order == 1u) ? 1.0 : 2.0;
      double const       alpha1    = (cur_order == 1u) ? 0.0 : -0.5;
      double const       g0_dt     = gamma0 / dt;
      dealii::Vector<double> v_hist(n_dofs);
      u_hist.equ(-alpha0 / dt, sol_n);
      u_hist.add(-alpha1 / dt, sol_nm1);
      v_hist.equ(-alpha0 / dt, vel_n);
      v_hist.add(-alpha1 / dt, vel_nm1);
      cv    = g0_dt;
      v_off = u_hist;
      ca    = g0_dt * g0_dt;
      a_off.equ(g0_dt, u_hist);
      a_off.add(1.0, v_hist);
    }
    else
    {
      double const g_fac = (1.0 - gamma_ga) / gamma_ga;
      cu                 = alpha_f;
      u_off.equ(1.0 - alpha_f, sol_n);
      cv = alpha_m * a_c;
      v_off.equ(1.0 - alpha_m - alpha_m * g_fac, udot_n);
      v_off.add(-alpha_m * a_c, sol_n);
      ca = alpha_m * a_c / alpha_f * cv;
      // v_{n+1} - v_n at U = 0, then vdot_{n+alpha_m} offset.
      dealii::Vector<double> dv0(n_dofs);
      dv0.equ(1.0 / alpha_f, v_off);
      dv0.add(-(1.0 - alpha_f) / alpha_f - 1.0, vel_n);
      a_off.equ(1.0 - alpha_m - alpha_m * g_fac, vdot_n);
      a_off.add(alpha_m * a_c, dv0);
      cp = alpha_f;
      p_off.equ(1.0 - alpha_f, sol_n);
      t_eval = t_np - (1.0 - alpha_f) * dt;
    }

    dealii::Vector<double> sol_np(sol_n);
    if(gen_alpha)
      sol_np.add(dt, udot_n);
    else if(not(bdf_order == 1 or (step == 1 and low_start)))
    {
      sol_np.equ(2.0, sol_n);
      sol_np.add(-1.0, sol_nm1);
    }
    zero_constraints.distribute(sol_np);

    double b_y = 0.0;
    if(case_name == "beam")
    {
      double const s = std::sin(0.5 * dealii::numbers::PI * std::min(1.0, t_eval / beam_t_ramp));
      b_y            = beam_load_y * s * s;
    }
    double p_ext_t = 0.0;
    if(case_name == "robin_block")
    {
      // Match ExaDG get_robin_exterior_pressure ramp convention.
      Structure::RobinParameters rp(true, true, robin_c, robin_k, robin_p_ext, robin_ramp);
      p_ext_t = Structure::get_robin_exterior_pressure(rp, t_eval);
    }

    bool         conv  = false;
    double       res0  = 0.0;
    unsigned int n_it  = 0;
    unsigned int maxit = 25;
    for(; n_it < maxit; ++n_it)
    {
      system_matrix = 0.0;
      dealii::Vector<double> residual(n_dofs);
      dealii::Vector<double> ue(n_dofs), ve(n_dofs), ae(n_dofs), pe(n_dofs);
      ue.equ(cu, sol_np);
      ue.add(1.0, u_off);
      ve.equ(cv, sol_np);
      ve.add(1.0, v_off);
      ae.equ(ca, sol_np);
      ae.add(1.0, a_off);
      pe.equ(cp, sol_np);
      pe.add(1.0, p_off);

      unsigned int const                           dofs_per_cell = fe.n_dofs_per_cell();
      dealii::FullMatrix<double>                   cell_mat(dofs_per_cell, dofs_per_cell);
      dealii::Vector<double>                       cell_res(dofs_per_cell);
      std::vector<dealii::types::global_dof_index> local_dof_indices(dofs_per_cell);

      for(auto const & cell : dof_handler.active_cell_iterators())
      {
        fe_values.reinit(cell);
        cell_mat = 0.0;
        cell_res = 0.0;
        cell->get_dof_indices(local_dof_indices);

        std::vector<dealii::Tensor<1, 2>> v_q(quad.size()), a_q(quad.size());
        std::vector<dealii::Tensor<2, 2>> gu_q(quad.size()), gv_q(quad.size()), gU_q(quad.size());
        std::vector<double>               p_q(quad.size());
        fe_values[disp].get_function_values(ve, v_q);
        fe_values[disp].get_function_values(ae, a_q);
        fe_values[disp].get_function_gradients(ue, gu_q);
        fe_values[disp].get_function_gradients(ve, gv_q);
        fe_values[disp].get_function_gradients(sol_np, gU_q);
        fe_values[pres].get_function_values(pe, p_q);

        for(unsigned int q = 0; q < quad.size(); ++q)
        {
          double const         JxW = fe_values.JxW(q);
          dealii::Tensor<1, 2> f_b;
          f_b[1] = rho0 * b_y;

          dealii::Tensor<2, 2> F = gu_q[q];
          F[0][0] += 1.0;
          F[1][1] += 1.0;
          dealii::Tensor<2, 2> const H = Structure::compute_cofactor<2, double>(F);
          double const               J = dealii::determinant(F);
          dealii::Tensor<2, 2> const P =
            mu * F - p_q[q] * H + (alpha_aug_mono * mu) * (J - 1.0) * H;

          // Constraint at the end state (J form) or velocity form at t_{n+alpha_f}.
          dealii::Tensor<2, 2> FU = gU_q[q];
          FU[0][0] += 1.0;
          FU[1][1] += 1.0;
          dealii::Tensor<2, 2> const HU = Structure::compute_cofactor<2, double>(FU);
          double const constr = rate_form ? dealii::scalar_product(H, gv_q[q]) :
                                            dealii::determinant(FU) - 1.0;

          for(unsigned int i = 0; i < dofs_per_cell; ++i)
          {
            dealii::Tensor<1, 2> const wi  = fe_values[disp].value(i, q);
            dealii::Tensor<2, 2> const gwi = fe_values[disp].gradient(i, q);
            double const               qi  = fe_values[pres].value(i, q);

            cell_res(i) += ((rho0 * (a_q[q] + d0 * v_q[q]) - f_b) * wi +
                            dealii::scalar_product(P, gwi) - qi * constr) *
                           JxW;

            for(unsigned int j = 0; j < dofs_per_cell; ++j)
            {
              dealii::Tensor<1, 2> const duj  = fe_values[disp].value(j, q);
              dealii::Tensor<2, 2> const gduj = fe_values[disp].gradient(j, q);
              double const               dpj  = fe_values[pres].value(j, q);

              dealii::Tensor<2, 2> const dH =
                Structure::compute_cofactor_directional_derivative<2, double>(F, gduj);
              double const               dJ = dealii::scalar_product(H, gduj);
              dealii::Tensor<2, 2> const dP =
                cu * (mu * gduj - p_q[q] * dH + (alpha_aug_mono * mu) * (dJ * H + (J - 1.0) * dH)) -
                cp * dpj * H;
              double const dconstr = rate_form ? cu * dealii::scalar_product(dH, gv_q[q]) +
                                                   cv * dealii::scalar_product(H, gduj) :
                                                 dealii::scalar_product(HU, gduj);

              cell_mat(i, j) += (rho0 * (ca + d0 * cv) * (duj * wi) +
                                 dealii::scalar_product(dP, gwi) - qi * dconstr) *
                                JxW;
            }
          }
        }

        if(case_name == "robin_block")
        {
          for(auto const f : cell->face_indices())
          {
            if(cell->face(f)->at_boundary() and cell->face(f)->boundary_id() == 1)
            {
              fe_face.reinit(cell, f);
              std::vector<dealii::Tensor<1, 2>> fu_q(fquad.size()), fv_q(fquad.size());
              std::vector<dealii::Tensor<2, 2>> fgu_q(fquad.size());
              fe_face[disp].get_function_values(ue, fu_q);
              fe_face[disp].get_function_values(ve, fv_q);
              fe_face[disp].get_function_gradients(ue, fgu_q);

              for(unsigned int q = 0; q < fquad.size(); ++q)
              {
                double const               JxW = fe_face.JxW(q);
                dealii::Tensor<1, 2> const N   = fe_face.normal_vector(q);
                dealii::Tensor<2, 2>       F   = fgu_q[q];
                F[0][0] += 1.0;
                F[1][1] += 1.0;
                dealii::Tensor<2, 2> const H = Structure::compute_cofactor<2, double>(F);

                dealii::Tensor<1, 2> const tr =
                  -robin_k * (N * fu_q[q]) * N - robin_c * (N * fv_q[q]) * N - p_ext_t * (H * N);
                double const kc_fac = robin_k * cu + robin_c * cv;

                for(unsigned int i = 0; i < dofs_per_cell; ++i)
                {
                  dealii::Tensor<1, 2> const wi = fe_face[disp].value(i, q);
                  cell_res(i) -= (tr * wi) * JxW;

                  for(unsigned int j = 0; j < dofs_per_cell; ++j)
                  {
                    dealii::Tensor<1, 2> const duj  = fe_face[disp].value(j, q);
                    dealii::Tensor<2, 2> const gduj = fe_face[disp].gradient(j, q);
                    dealii::Tensor<2, 2> const dH =
                      Structure::compute_cofactor_directional_derivative<2, double>(F, gduj);
                    cell_mat(i, j) +=
                      (kc_fac * (N * duj) * (N * wi) + cu * p_ext_t * ((dH * N) * wi)) * JxW;
                  }
                }
              }
            }
          }
        }

        zero_constraints.distribute_local_to_global(
          cell_mat, cell_res, local_dof_indices, system_matrix, residual);
      }

      double const res_norm = residual.l2_norm();
      if(n_it == 0)
        res0 = res_norm;
      if(res_norm <= newton_abs or (n_it > 0 and res_norm <= newton_rel * res0))
      {
        conv = true;
        break;
      }

      dealii::SparseDirectUMFPACK direct;
      direct.initialize(system_matrix);
      dealii::Vector<double> delta(n_dofs);
      residual *= -1.0;
      direct.vmult(delta, residual);
      zero_constraints.distribute(delta);
      sol_np += delta;
      if(delta.l2_norm() <= 1.e-12)
      {
        conv = true;
        ++n_it;
        break;
      }
    }

    total_newton += n_it;
    if(not conv or not std::isfinite(sol_np.l2_norm()))
    {
      summary.status = "BLOWUP@" + std::to_string(step);
      break;
    }

    if(not gen_alpha)
    {
      dealii::Vector<double> vel_np(n_dofs);
      vel_np.equ(cv, sol_np);
      vel_np.add(1.0, u_hist);
      sol_nm1 = sol_n;
      sol_n   = sol_np;
      vel_nm1 = vel_n;
      vel_n   = vel_np;
    }
    else
    {
      double const           g_fac = (1.0 - gamma_ga) / gamma_ga;
      dealii::Vector<double> udot_np(n_dofs), v_af(n_dofs), v_np(n_dofs), vdot_np(n_dofs);
      udot_np.equ(a_c, sol_np);
      udot_np.add(-a_c, sol_n);
      udot_np.add(-g_fac, udot_n);
      v_af.equ(1.0 - alpha_m, udot_n);
      v_af.add(alpha_m, udot_np);
      v_np.equ(1.0 / alpha_f, v_af);
      v_np.add(-(1.0 - alpha_f) / alpha_f, vel_n);
      vdot_np.equ(a_c, v_np);
      vdot_np.add(-a_c, vel_n);
      vdot_np.add(-g_fac, vdot_n);
      sol_nm1 = sol_n;
      sol_n   = sol_np;
      udot_n  = udot_np;
      vel_nm1 = vel_n;
      vel_n   = v_np;
      vdot_n  = vdot_np;
    }

    // Step diagnostics (err_u, err_v, err_p, err_J, tip_uy) at t_{n+1}.
    double l2_u_sq = 0.0, l2_v_sq = 0.0, l2_p_sq = 0.0, l2_J_sq = 0.0, linf_J = 0.0;
    double p_eq_val = mu / (lambda_eq * lambda_eq);
    for(auto const & cell : dof_handler.active_cell_iterators())
    {
      fe_values.reinit(cell);
      std::vector<dealii::Tensor<1, 2>> u_q(quad.size()), v_q(quad.size());
      std::vector<dealii::Tensor<2, 2>> gu_q(quad.size());
      std::vector<double>               p_q(quad.size());
      fe_values[disp].get_function_values(sol_n, u_q);
      fe_values[disp].get_function_values(vel_n, v_q);
      fe_values[disp].get_function_gradients(sol_n, gu_q);
      fe_values[pres].get_function_values(sol_n, p_q);

      for(unsigned int q = 0; q < quad.size(); ++q)
      {
        double const         JxW = fe_values.JxW(q);
        dealii::Tensor<2, 2> F   = gu_q[q];
        F[0][0] += 1.0;
        F[1][1] += 1.0;
        double const eJ = std::abs(dealii::determinant(F) - 1.0);
        l2_J_sq += eJ * eJ * JxW;
        linf_J = std::max(linf_J, eJ);

        dealii::Point<2> const X = fe_values.quadrature_point(q);
        if(case_name == "robin_block")
        {
          dealii::Tensor<1, 2> u_ex;
          u_ex[0] = (lambda_eq - 1.0) * X[0];
          u_ex[1] = (1.0 / lambda_eq - 1.0) * X[1];
          l2_u_sq += (u_q[q] - u_ex).norm_square() * JxW;
          double const ep = p_q[q] - p_eq_val;
          l2_p_sq += ep * ep * JxW;
        }
        else if(case_name == "disk")
        {
          l2_u_sq += (u_q[q] - disk_u(X, t_np)).norm_square() * JxW;
          l2_v_sq += (v_q[q] - disk_v(X, t_np)).norm_square() * JxW;
          double const ep = p_q[q] - disk_p(X);
          l2_p_sq += ep * ep * JxW;
        }
      }
    }

    summary.err_u_L2   = std::sqrt(l2_u_sq);
    summary.err_v_L2   = std::sqrt(l2_v_sq);
    summary.err_p_L2   = std::sqrt(l2_p_sq);
    summary.err_J_L2   = std::sqrt(l2_J_sq);
    summary.err_J_Linf = linf_J;
    summary.tip_uy =
      (tip_uy_dof != dealii::numbers::invalid_unsigned_int) ? std::abs(sol_n[tip_uy_dof]) : 0.0;

    if(ts_file.is_open())
    {
      std::array<double, 3> rm = {0.0, 0.0, 0.0};
      if(case_name == "robin_block")
        rm = robin_face_means_2d(mapping, dof_handler, sol_n, vel_n, 0, dof_handler, sol_n, 2, 1, mpi_comm);
      ts_file << t_np << "," << summary.err_u_L2 << "," << summary.err_p_L2 << ","
              << summary.err_J_L2 << "," << summary.tip_uy << "," << rm[0] << "," << rm[1] << ","
              << rm[2] << "\n";
    }
  }

  summary.solve_wall_s  = timer_solve.wall_time();
  summary.avg_newton_it = static_cast<double>(total_newton) / std::max(1u, n_steps);
  summary.peak_rss_mb   = get_peak_rss_mb();

  if(summary.status == "OK" and case_name == "disk")
  {
    auto const le = compute_angular_momentum_and_energy_2d(
      mapping, dof_handler, 0, sol_n, vel_n, rho0, mu, deg_u + 2, mpi_comm);
    summary.ang_mom_drift = std::abs(le.first - L0) / std::abs(L0);
    summary.energy_drift  = (le.second - E0) / E0;
  }
  if(summary.status == "OK" and not field_csv.empty())
    write_field_export_2d(field_csv,
                          mapping,
                          dof_handler,
                          0,
                          sol_n,
                          dof_handler,
                          2,
                          sol_n,
                          case_name == "robin_block" ? 1 : -1,
                          deg_u + 2);
  return summary;
}

template<int dim>
StudySummary
run_splitting_study(PTree const & pt, MPI_Comm const & mpi_comm)
{
  std::string const  case_name = pt.get<std::string>("Case", "stretch");
  unsigned int const deg_u     = pt.get<unsigned int>("Degree", 2);
  std::string const  p_deg_str = pt.get<std::string>("PressureDegree", "MixedOrder");
  auto const         p_deg = (p_deg_str == "EqualOrder") ? Structure::PressureDegree::EqualOrder :
                                                           Structure::PressureDegree::MixedOrder;
  unsigned int const n_ref = pt.get<unsigned int>("RefineSpace", 2);
  unsigned int const bdf_order = pt.get<unsigned int>("BDFOrder", 2);
  bool const         low_start = pt.get<bool>("StartWithLowOrder", true);
  double const       dt        = pt.get<double>("TimeStepSize", 0.01);
  double const       t_end     = pt.get<double>("EndTime", 0.4);
  double const       mu =
    pt.get<double>("Mu", (case_name == "robin_block" or case_name == "tube_3d") ? 1.0 : 4.0);
  double const rho0 = pt.get<double>("Rho0", 1.0);
  double const d0 =
    pt.get<double>("WeakDamping",
                   (case_name == "robin_block" or case_name == "tube_3d") ? 2.0 : 0.0);
  double const      c1        = pt.get<double>("LerayFactor", bdf_order == 1 ? 1.0 : 0.75);
  double const      c0        = pt.get<double>("VolumePenaltyFactor", bdf_order == 1 ? 0.5 : 0.25);
  double const      c1_start  = pt.get<double>("LerayFactorStartup", 1.0);
  double const      c0_start  = pt.get<double>("VolumePenaltyFactorStartup", 0.5);
  // Baumgarte cap c0(dt) = c0 min(1, (dt/dt_*)^2); 0 = fixed c0.
  double const      c0_dtstar = pt.get<double>("VolumePenaltyCrossoverTimeStep", 0.02);
  double const      alpha_aug = pt.get<double>("AugmentedLagrangianFactor", 10.0);
  double const      gamma_gd  = pt.get<double>("GradDivParameter", 0.0);
  std::string const cof_str   = pt.get<std::string>("CofactorTreatment", "Implicit");
  auto const        divpe_rec =
    parse_divpe(pt.get<std::string>("StressDivergenceRecovery", "ProjectedC0"));
  bool const         iso_bc     = pt.get<bool>("IsochoricTractionBC", true);
  bool const         inc_hdot   = pt.get<bool>("IncludeGeometricRate", true);
  bool const         leray_hist = pt.get<bool>("LerayUseBDFHistory", false);
  bool const         dash_trace = pt.get<bool>("DashpotInPressureTrace", true);
  bool const         print_diag = pt.get<bool>("PrintStepDiagnostics", false);
  unsigned int const n_subit    = pt.get<unsigned int>("SubIterations", 1);
  double const       robin_imp  = pt.get<double>("RobinPressureImpedanceFactor", 0.0);
  double const       robin_rlx  = pt.get<double>("RobinTraceRelaxation", 1.0);
  bool const         all_dir    = pt.get<bool>("AllDirichlet", false);
  bool const         exact_p0   = pt.get<bool>("ExactInitialPressure", not low_start);
  std::string const  ts_csv     = pt.get<std::string>("TimeSeriesCSV", "");
  std::string const  vtu_dir    = pt.get<std::string>("VtuDirectory", "");
  unsigned int const vtu_every  = pt.get<unsigned int>("VtuEverySteps", 1);
  std::string const  modal_csv  = pt.get<std::string>("ModalMatrixOutputCSV", "");
  std::string const  field_csv  = pt.get<std::string>("FieldExportCSV", "");
  double const       modal_eps  = pt.get<double>("ModalPerturbation", 1.e-7);
  // Momentum-PPE passes in the exported one-step map (default: SubIterations).
  unsigned int const modal_passes = pt.get<unsigned int>("ModalMatrixPasses", n_subit);

  dealii::Timer timer_setup;
  timer_setup.restart();

  Structure::Parameters param;
  param.problem_type             = Structure::ProblemType::Unsteady;
  param.large_deformation        = true;
  param.body_force               = (case_name == "mms" or case_name == "beam");
  param.pull_back_traction       = (case_name == "robin_block" or case_name == "tube_3d");
  param.density                  = rho0;
  param.weak_damping_active      = (d0 > 0.0);
  param.weak_damping_coefficient = d0;
  param.start_time               = 0.0;
  param.end_time                 = t_end;
  param.time_step_size           = dt;
  param.temporal_discretization  = Structure::TemporalDiscretizationScheme::BDFConsistentSplitting;
  param.bdf_order                = bdf_order;
  param.bdf_start_with_low_order = low_start;
  param.grid.triangulation_type  = TriangulationType::Distributed;
  param.grid.element_type        = ElementType::Hypercube;
  param.grid.n_refine_global     = n_ref;
  param.degree                   = deg_u;
  unsigned int const default_map = (case_name == "disk" or case_name == "tube_3d") ? 2u : 1u;
  param.mapping_degree           = pt.get<unsigned int>("MappingDegree", default_map);
  param.mapping_degree_coarse_grids = param.mapping_degree;
  param.pressure_degree             = p_deg;

  param.splitting_cofactor_treatment            = (cof_str == "Extrapolated") ?
                                                    Structure::CofactorTreatment::Extrapolated :
                                                    Structure::CofactorTreatment::Implicit;
  param.splitting_stress_divergence_recovery    = divpe_rec;
  param.splitting_isochoric_traction_bc         = iso_bc;
  param.splitting_include_geometric_rate        = inc_hdot;
  param.splitting_leray_use_bdf_history         = leray_hist;
  param.splitting_leray_factor                  = c1;
  param.splitting_volume_penalty_factor         = c0;
  param.splitting_leray_factor_startup          = c1_start;
  param.splitting_volume_penalty_factor_startup = c0_start;
  param.splitting_volume_penalty_crossover_time_step = c0_dtstar;
  param.splitting_augmented_lagrangian_factor   = alpha_aug;
  param.splitting_grad_div_parameter            = gamma_gd;
  param.splitting_dashpot_in_pressure_trace     = dash_trace;
  param.splitting_subiterations                 = n_subit;
  param.splitting_robin_pressure_impedance_factor = robin_imp;
  param.splitting_robin_trace_relaxation          = robin_rlx;
  param.splitting_robin_pressure_impedance_spring_factor =
    pt.get<double>("RobinPressureImpedanceSpringFactor", -1.0);
  param.splitting_robin_pressure_impedance_cap = pt.get<double>("RobinPressureImpedanceCap", 0.0);
  param.splitting_pressure_increment_correction   = pt.get<double>("PressureIncrementCorrection", 0.0);
  param.splitting_print_step_diagnostics        = print_diag;

  double const newton_abs = pt.get<double>("NewtonAbsTol", 1.e-11);
  double const newton_rel = pt.get<double>("NewtonRelTol", 1.e-9);
  double const lin_abs    = pt.get<double>("LinearAbsTol", 1.e-12);
  double const lin_rel    = pt.get<double>("LinearRelTol", 1.e-9);
  param.newton_solver_data   = Newton::SolverData(25, newton_abs, newton_rel);
  param.solver_data          = SolverData(1000, lin_abs, lin_rel, LinearSolver::GMRES, 50);
  param.pressure_solver_data = SolverData(1000, lin_abs, lin_rel, LinearSolver::CG, 50);
  param.preconditioner = parse_preconditioner(pt.get<std::string>("Preconditioner", "PointJacobi"));
  param.pressure_preconditioner =
    parse_preconditioner(pt.get<std::string>("PressurePreconditioner", "PointJacobi"));
  param.multigrid_data.type          = parse_mg_type(pt.get<std::string>("MultigridType", "hpMG"));
  param.pressure_multigrid_data.type = parse_mg_type(
    pt.get<std::string>("PressureMultigridType", pt.get<std::string>("MultigridType", "hpMG")));
  param.update_preconditioner = true;
  param.update_preconditioner_every_time_steps =
    pt.get<unsigned int>("UpdatePreconditionerEveryTimeSteps", 1);
  param.check();

  auto                                            grid = std::make_shared<Grid<dim>>();
  std::shared_ptr<dealii::Mapping<dim>>           mapping;
  std::shared_ptr<MultigridMappings<dim, double>> mg_mappings;

  double const       tube_A      = pt.get<double>("TubeInnerRadius", 1.0);
  double const       tube_B      = pt.get<double>("TubeOuterRadius", 1.5);
  double const       tube_L      = pt.get<double>("TubeLength", 0.25);
  unsigned int const tube_n_circ = pt.get<unsigned int>("TubeCircumferentialCells", 2);
  unsigned int const tube_n_ax   = pt.get<unsigned int>("TubeAxialCells", 1);

  auto create_tria = [&](dealii::Triangulation<dim> &                             tria,
                         std::vector<dealii::GridTools::PeriodicFacePair<
                           typename dealii::Triangulation<dim>::cell_iterator>> & periodic_faces,
                         unsigned int const                                       global_ref,
                         std::vector<unsigned int> const &                        local_ref) {
    (void)periodic_faces;
    (void)local_ref;
    if constexpr(dim == 2)
    {
      if(case_name == "disk")
      {
        dealii::GridGenerator::hyper_ball_balanced(tria, dealii::Point<2>(), 1.0);
        for(auto & cell : tria.active_cell_iterators())
        {
          cell->set_material_id(0);
          for(auto const f : cell->face_indices())
            if(cell->face(f)->at_boundary())
              cell->face(f)->set_all_boundary_ids(1);
        }
      }
      else if(case_name == "beam")
      {
        dealii::GridGenerator::subdivided_hyper_rectangle(
          tria, {4u, 1u}, dealii::Point<2>(0.0, 0.0), dealii::Point<2>(4.0, 1.0), true);
        for(auto & cell : tria.active_cell_iterators())
          cell->set_material_id(0);
      }
      else
      {
        dealii::GridGenerator::hyper_cube(tria, 0.0, 1.0, true);
        for(auto & cell : tria.active_cell_iterators())
          cell->set_material_id(0);
      }
    }
    else
    {
      if(case_name == "tube_3d")
      {
        dealii::Triangulation<2> annulus;
        dealii::GridGenerator::quarter_hyper_shell(
          annulus, dealii::Point<2>(), tube_A, tube_B, tube_n_circ);
        dealii::GridGenerator::extrude_triangulation(annulus, tube_n_ax + 1, tube_L, tria);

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
            else if(std::abs(x[2] - tube_L) < tol)
              face->set_boundary_id(5);
            else if(std::abs(x[0]) < tol)
              face->set_boundary_id(2);
            else if(std::abs(x[1]) < tol)
              face->set_boundary_id(3);
            else if(std::hypot(x[0], x[1]) < 0.5 * (tube_A + tube_B))
              face->set_boundary_id(0);
            else
              face->set_boundary_id(1);
          }
        }
        tria.set_all_manifold_ids(0);
        tria.set_manifold(0, dealii::CylindricalManifold<3>(2));
      }
      else
      {
        dealii::GridGenerator::hyper_cube(tria, 0.0, 1.0, true);
        for(auto & cell : tria.active_cell_iterators())
          cell->set_material_id(0);
      }
    }

    if(global_ref > 0)
      tria.refine_global(global_ref);
  };

  GridUtilities::create_triangulation_with_multigrid<dim>(
    *grid, mpi_comm, param.grid, param.involves_h_multigrid(), create_tria, {});
  GridUtilities::create_mapping_with_multigrid(mapping,
                                               mg_mappings,
                                               param.grid.element_type,
                                               param.mapping_degree,
                                               param.mapping_degree_coarse_grids,
                                               param.involves_h_multigrid());

  auto bc = std::make_shared<Structure::BoundaryDescriptor<dim>>();
  auto ff = std::make_shared<Structure::FieldFunctions<dim>>();
  auto md = std::make_shared<Structure::MaterialDescriptor>();
  md->emplace(0,
              std::make_shared<Structure::IncompressibleNeoHookeanData<dim>>(
                Structure::MaterialType::IncompressibleNeoHookean,
                mu,
                0.0,
                dim == 2 ? Structure::Type2D::PlaneStrain : Structure::Type2D::Undefined));

  std::shared_ptr<dealii::Function<dim>> exact_u_fn, exact_v_fn, exact_p_fn;
  std::function<
    dealii::Tensor<1, dim>(dealii::Point<dim> const &, dealii::Tensor<1, dim> const &, double)>
                                       exact_tr_fn;
  std::set<dealii::types::boundary_id> dirichlet_bids;
  bool                                 has_exact          = false;
  bool                                 has_exact_traction = false;
  bool                                 tr_dirichlet_only  = false;

  if(case_name == "stretch")
  {
    AnalyticalStretch<dim> exact;
    exact.mu           = mu;
    exact.rho0         = rho0;
    exact.amp          = pt.get<double>("Amplitude", 0.25);
    exact.omega        = pt.get<double>("Omega", 2.0);
    has_exact          = true;
    has_exact_traction = true;
    tr_dirichlet_only  = not all_dir;

    exact_u_fn = std::make_shared<VectorLambdaFunction<
      dim,
      std::function<dealii::Tensor<1, dim>(dealii::Point<dim> const &, double)>>>(
      [exact](dealii::Point<dim> const & X, double t) { return exact.u(X, t); });
    exact_v_fn = std::make_shared<VectorLambdaFunction<
      dim,
      std::function<dealii::Tensor<1, dim>(dealii::Point<dim> const &, double)>>>(
      [exact](dealii::Point<dim> const & X, double t) { return exact.v(X, t); });
    auto exact_a_fn = std::make_shared<VectorLambdaFunction<
      dim,
      std::function<dealii::Tensor<1, dim>(dealii::Point<dim> const &, double)>>>(
      [exact](dealii::Point<dim> const & X, double t) { return exact.a(X, t); });
    exact_p_fn = std::make_shared<
      ScalarLambdaFunction<dim, std::function<double(dealii::Point<dim> const &, double)>>>(
      [exact](dealii::Point<dim> const & X, double t) { return exact.p(X, t); });
    exact_tr_fn = [exact](dealii::Point<dim> const &     X,
                          dealii::Tensor<1, dim> const & N,
                          double                         t) { return exact.traction(X, N, t); };

    for(dealii::types::boundary_id bid = 0; bid < 2 * dim; ++bid)
    {
      if(all_dir or (bid % 2 == 0))
      {
        dirichlet_bids.insert(bid);
        bc->dirichlet_bc.emplace(
          bid,
          std::make_shared<VectorLambdaFunction<
            dim,
            std::function<dealii::Tensor<1, dim>(dealii::Point<dim> const &, double)>>>(
            [exact](dealii::Point<dim> const & X, double t) { return exact.u(X, t); }));
        bc->dirichlet_bc_initial_acceleration.emplace(bid, exact_a_fn);
        bc->dirichlet_bc_acceleration.emplace(
          bid,
          std::make_shared<VectorLambdaFunction<
            dim,
            std::function<dealii::Tensor<1, dim>(dealii::Point<dim> const &, double)>>>(
            [exact](dealii::Point<dim> const & X, double t) { return exact.a(X, t); }));
        bc->dirichlet_bc_component_mask.emplace(bid, dealii::ComponentMask(dim, true));
      }
      else
      {
        dealii::Tensor<1, dim> N;
        N[bid / 2] = 1.0;
        bc->neumann_bc.emplace(
          bid,
          std::make_shared<VectorLambdaFunction<
            dim,
            std::function<dealii::Tensor<1, dim>(dealii::Point<dim> const &, double)>>>(
            [exact, N](dealii::Point<dim> const & X, double t) {
              return exact.traction(X, N, t);
            }));
      }
    }

    ff->right_hand_side      = std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim);
    ff->initial_displacement = exact_u_fn;
    ff->initial_velocity     = exact_v_fn;
    if(exact_p0)
      ff->initial_pressure = exact_p_fn;
  }
  else if(case_name == "mms")
  {
    AnalyticalMMS<dim> exact;
    exact.mu           = mu;
    exact.rho0         = rho0;
    exact.amp          = pt.get<double>("Amplitude", 0.12);
    exact.omega        = pt.get<double>("Omega", 2.0);
    exact.paper_mode   = (pt.get<std::string>("PressureMode", "paper") == "paper");
    has_exact          = true;
    has_exact_traction = true;
    tr_dirichlet_only  = true;

    exact_u_fn = std::make_shared<VectorLambdaFunction<
      dim,
      std::function<dealii::Tensor<1, dim>(dealii::Point<dim> const &, double)>>>(
      [exact](dealii::Point<dim> const & X, double t) { return exact.u(X, t); });
    exact_v_fn = std::make_shared<VectorLambdaFunction<
      dim,
      std::function<dealii::Tensor<1, dim>(dealii::Point<dim> const &, double)>>>(
      [exact](dealii::Point<dim> const & X, double t) { return exact.v(X, t); });
    auto exact_a_fn = std::make_shared<VectorLambdaFunction<
      dim,
      std::function<dealii::Tensor<1, dim>(dealii::Point<dim> const &, double)>>>(
      [exact](dealii::Point<dim> const & X, double t) { return exact.a(X, t); });
    exact_p_fn = std::make_shared<
      ScalarLambdaFunction<dim, std::function<double(dealii::Point<dim> const &, double)>>>(
      [exact](dealii::Point<dim> const & X, double t) { return exact.p(X, t); });
    exact_tr_fn = [exact](dealii::Point<dim> const &     X,
                          dealii::Tensor<1, dim> const & N,
                          double                         t) { return exact.traction(X, N, t); };

    for(dealii::types::boundary_id bid = 0; bid < 2 * dim; ++bid)
    {
      if(bid % 2 == 0)
      {
        dirichlet_bids.insert(bid);
        bc->dirichlet_bc.emplace(
          bid,
          std::make_shared<VectorLambdaFunction<
            dim,
            std::function<dealii::Tensor<1, dim>(dealii::Point<dim> const &, double)>>>(
            [exact](dealii::Point<dim> const & X, double t) { return exact.u(X, t); }));
        bc->dirichlet_bc_initial_acceleration.emplace(bid, exact_a_fn);
        bc->dirichlet_bc_acceleration.emplace(
          bid,
          std::make_shared<VectorLambdaFunction<
            dim,
            std::function<dealii::Tensor<1, dim>(dealii::Point<dim> const &, double)>>>(
            [exact](dealii::Point<dim> const & X, double t) { return exact.a(X, t); }));
        bc->dirichlet_bc_component_mask.emplace(bid, dealii::ComponentMask(dim, true));
      }
      else
      {
        dealii::Tensor<1, dim> N;
        N[bid / 2] = 1.0;
        bc->neumann_bc.emplace(
          bid,
          std::make_shared<VectorLambdaFunction<
            dim,
            std::function<dealii::Tensor<1, dim>(dealii::Point<dim> const &, double)>>>(
            [exact, N](dealii::Point<dim> const & X, double t) {
              return exact.traction(X, N, t);
            }));
      }
    }

    ff->right_hand_side = std::make_shared<VectorLambdaFunction<
      dim,
      std::function<dealii::Tensor<1, dim>(dealii::Point<dim> const &, double)>>>(
      [exact](dealii::Point<dim> const & X, double t) { return exact.f0(X, t); });
    ff->initial_displacement = exact_u_fn;
    ff->initial_velocity     = exact_v_fn;
    if(exact_p0)
      ff->initial_pressure = exact_p_fn;
  }
  else if(case_name == "disk")
  {
    double const omega = pt.get<double>("Omega", 1.0);
    has_exact          = true;
    has_exact_traction = true;
    tr_dirichlet_only  = false;

    exact_u_fn = std::make_shared<VectorLambdaFunction<
      dim,
      std::function<dealii::Tensor<1, dim>(dealii::Point<dim> const &, double)>>>(
      [omega](dealii::Point<dim> const & X, double t) {
        double const           c = std::cos(omega * t);
        double const           s = std::sin(omega * t);
        dealii::Tensor<1, dim> r;
        r[0] = (c - 1.0) * X[0] - s * X[1];
        r[1] = s * X[0] + (c - 1.0) * X[1];
        return r;
      });
    exact_v_fn = std::make_shared<VectorLambdaFunction<
      dim,
      std::function<dealii::Tensor<1, dim>(dealii::Point<dim> const &, double)>>>(
      [omega](dealii::Point<dim> const & X, double t) {
        double const           c = std::cos(omega * t);
        double const           s = std::sin(omega * t);
        dealii::Tensor<1, dim> r;
        r[0] = omega * (-s * X[0] - c * X[1]);
        r[1] = omega * (c * X[0] - s * X[1]);
        return r;
      });
    exact_p_fn = std::make_shared<
      ScalarLambdaFunction<dim, std::function<double(dealii::Point<dim> const &, double)>>>(
      [mu, rho0, omega](dealii::Point<dim> const & X, double) {
        return mu - 0.5 * rho0 * omega * omega * (1.0 - X.norm_square());
      });
    exact_tr_fn = [](dealii::Point<dim> const &, dealii::Tensor<1, dim> const &, double) {
      return dealii::Tensor<1, dim>();
    };

    bc->neumann_bc.emplace(1, std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim));
    ff->right_hand_side      = std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim);
    ff->initial_displacement = exact_u_fn;
    ff->initial_velocity     = exact_v_fn;
    if(exact_p0)
      ff->initial_pressure = exact_p_fn;
  }
  else if(case_name == "beam")
  {
    double const load_y = pt.get<double>("BeamLoadY", -0.15);
    double const t_ramp = pt.get<double>("BeamRampTime", 0.5);

    bc->dirichlet_bc.emplace(0, std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim));
    bc->dirichlet_bc_initial_acceleration.emplace(
      0, std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim));
    bc->dirichlet_bc_acceleration.emplace(
      0, std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim));
    bc->dirichlet_bc_component_mask.emplace(0, dealii::ComponentMask(dim, true));
    for(dealii::types::boundary_id bid = 1; bid < 2 * dim; ++bid)
      bc->neumann_bc.emplace(bid, std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim));

    ff->right_hand_side = std::make_shared<VectorLambdaFunction<
      dim,
      std::function<dealii::Tensor<1, dim>(dealii::Point<dim> const &, double)>>>(
      [rho0, load_y, t_ramp](dealii::Point<dim> const &, double t) {
        dealii::Tensor<1, dim> b;
        double const           s = std::sin(0.5 * dealii::numbers::PI * std::min(1.0, t / t_ramp));
        b[1]                     = rho0 * load_y * s * s;
        return b;
      });
    ff->initial_displacement = std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim);
    ff->initial_velocity     = std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim);
    if(exact_p0)
      ff->initial_pressure = std::make_shared<dealii::Functions::ConstantFunction<dim>>(mu);
  }
  else if(case_name == "robin_block")
  {
    double const k      = pt.get<double>("RobinSpring", 2.0);
    double const c      = pt.get<double>("RobinDashpot", 2.0);
    double const p_ext  = pt.get<double>("RobinExteriorPressure", -0.5);
    double const t_ramp = pt.get<double>("RobinRampTime", 1.0);
    has_exact           = true;

    double lambda = 1.0;
    for(unsigned int it = 0; it < 60; ++it)
    {
      double const f  = mu * (lambda - std::pow(lambda, -3)) + k * (lambda - 1.0) + p_ext / lambda;
      double const df = mu * (1.0 + 3.0 * std::pow(lambda, -4)) + k - p_ext / (lambda * lambda);
      lambda -= f / df;
    }

    exact_u_fn = std::make_shared<VectorLambdaFunction<
      dim,
      std::function<dealii::Tensor<1, dim>(dealii::Point<dim> const &, double)>>>(
      [lambda](dealii::Point<dim> const & X, double) {
        dealii::Tensor<1, dim> r;
        r[0] = (lambda - 1.0) * X[0];
        r[1] = (1.0 / lambda - 1.0) * X[1];
        return r;
      });
    exact_v_fn = std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim);
    exact_p_fn = std::make_shared<
      ScalarLambdaFunction<dim, std::function<double(dealii::Point<dim> const &, double)>>>(
      [mu, lambda](dealii::Point<dim> const &, double) { return mu / (lambda * lambda); });

    for(unsigned int const bid : {0u, 2u})
    {
      std::vector<bool> mask(dim, false);
      mask[bid / 2] = true;
      bc->dirichlet_bc.emplace(bid, std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim));
      bc->dirichlet_bc_initial_acceleration.emplace(
        bid, std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim));
      bc->dirichlet_bc_acceleration.emplace(
        bid, std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim));
      bc->dirichlet_bc_component_mask.emplace(bid, dealii::ComponentMask(mask));
    }
    bc->robin_bc.emplace(1, Structure::RobinParameters(true, true, c, k, p_ext, t_ramp));
    bc->neumann_bc.emplace(3, std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim));

    ff->right_hand_side      = std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim);
    ff->initial_displacement = std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim);
    ff->initial_velocity     = std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim);
    ff->initial_pressure     = std::make_shared<dealii::Functions::ConstantFunction<dim>>(mu);
  }
  else if(case_name == "tube_3d")
  {
    AssertThrow(dim == 3, dealii::ExcMessage("tube_3d requires Dim = 3."));
    double const p_in   = pt.get<double>("TubeInnerPressure", 0.3);
    double const k      = pt.get<double>("RobinSpring", 1.0);
    double const c      = pt.get<double>("RobinDashpot", 1.0);
    double const t_ramp = pt.get<double>("RobinRampTime", 1.0);
    has_exact           = true;

    auto const sigma_r_jump = [mu](double const d, double const s0, double const s1) {
      auto const F_int = [d](double const s) { return std::log((s - d) / s) - d / s; };
      return 0.5 * mu * (F_int(s1) - F_int(s0));
    };
    auto const residual = [&](double const a_cur) {
      double const d = a_cur * a_cur - tube_A * tube_A;
      double const b = std::sqrt(tube_B * tube_B + d);
      return -p_in + sigma_r_jump(d, a_cur * a_cur, b * b) + k * (b - tube_B) * tube_B / b;
    };
    double lo = tube_A, hi = 3.0 * tube_A;
    for(unsigned int it = 0; it < 200; ++it)
    {
      double const m = 0.5 * (lo + hi);
      if(residual(lo) * residual(m) <= 0.0)
        hi = m;
      else
        lo = m;
    }
    double const a = 0.5 * (lo + hi);
    double const d = a * a - tube_A * tube_A;

    exact_u_fn = std::make_shared<VectorLambdaFunction<
      dim,
      std::function<dealii::Tensor<1, dim>(dealii::Point<dim> const &, double)>>>(
      [d](dealii::Point<dim> const & X, double) {
        double const           R = std::hypot(X[0], X[1]);
        double const           s = (std::sqrt(R * R + d) / R) - 1.0;
        dealii::Tensor<1, dim> u;
        u[0] = s * X[0];
        u[1] = s * X[1];
        return u;
      });
    exact_v_fn = std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim);
    exact_p_fn = std::make_shared<
      ScalarLambdaFunction<dim, std::function<double(dealii::Point<dim> const &, double)>>>(
      [=](dealii::Point<dim> const & X, double) {
        double const R2      = X[0] * X[0] + X[1] * X[1];
        double const r2      = R2 + d;
        double const sigma_r = -p_in + sigma_r_jump(d, a * a, r2);
        return mu * R2 / r2 - sigma_r;
      });

    for(unsigned int const bid : {2u, 3u, 4u, 5u})
    {
      std::vector<bool> mask(dim, false);
      mask[bid < 4 ? bid - 2 : 2] = true;
      bc->dirichlet_bc.emplace(bid, std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim));
      bc->dirichlet_bc_initial_acceleration.emplace(
        bid, std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim));
      bc->dirichlet_bc_acceleration.emplace(
        bid, std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim));
      bc->dirichlet_bc_component_mask.emplace(bid, dealii::ComponentMask(mask));
    }
    bc->robin_bc.emplace(0, Structure::RobinParameters(true, true, 0.0, 0.0, p_in, t_ramp));
    bc->robin_bc.emplace(1, Structure::RobinParameters(true, true, c, k, 0.0, t_ramp));

    ff->right_hand_side      = std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim);
    ff->initial_displacement = std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim);
    ff->initial_velocity     = std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim);
    ff->initial_pressure     = std::make_shared<dealii::Functions::ConstantFunction<dim>>(mu);
  }
  else
  {
    AssertThrow(false, dealii::ExcMessage("Unknown study Case: " + case_name));
  }

  auto split_op = std::make_shared<Structure::OperatorConsistentSplitting<dim, double>>(
    grid, mapping, bc, ff, md, param, mpi_comm, mg_mappings);
  split_op->setup();

  Structure::TimeIntBDFConsistentSplitting<dim, double> ti(
    split_op, nullptr, nullptr, param, mpi_comm, true /* is_test */);
  ti.setup(false);
  ti.compute_consistent_initial_pressure_if_needed();

  StudySummary summary;
  summary.setup_wall_s = dealii::Utilities::MPI::max(timer_setup.wall_time(), mpi_comm);
  summary.n_dofs_u     = split_op->get_dof_handler_displacement().n_dofs();
  summary.n_dofs_p     = split_op->get_dof_handler_pressure().n_dofs();

  bool const    is_rank0 = (dealii::Utilities::MPI::this_mpi_process(mpi_comm) == 0);
  std::ofstream ts_file;
  if(is_rank0 and not ts_csv.empty())
  {
    std::filesystem::create_directories(std::filesystem::path(ts_csv).parent_path());
    ts_file.open(ts_csv);
    ts_file << "t,err_u_L2,err_p_L2,err_J_L2,tip_uy,robin_ux,robin_vx,robin_p\n";
    ts_file << std::scientific << std::setprecision(6);
  }

  dealii::LinearAlgebra::distributed::Vector<double> p_prev, p_prev2, p_star_snap;
  split_op->initialize_dof_vector_pressure(p_prev);
  split_op->initialize_dof_vector_pressure(p_prev2);
  split_op->initialize_dof_vector_pressure(p_star_snap);
  p_prev  = ti.get_pressure();
  p_prev2 = p_prev;

  double L0 = 0.0, E0 = 0.0;
  if constexpr(dim == 2)
  {
    if(case_name == "disk")
    {
      auto const le = compute_angular_momentum_and_energy_2d(*mapping,
                                                             split_op->get_dof_handler_displacement(),
                                                             0,
                                                             ti.get_displacement(),
                                                             ti.get_velocity(),
                                                             rho0,
                                                             mu,
                                                             deg_u + 2,
                                                             mpi_comm);
      L0            = le.first;
      E0            = le.second;
    }
  }

  dealii::Timer timer_solve;
  timer_solve.restart();
  unsigned int step = 0;

  while(not ti.finished())
  {
    ++step;
    if(step == 1 or bdf_order == 1)
      p_star_snap = p_prev;
    else
    {
      p_star_snap.equ(2.0, p_prev);
      p_star_snap.add(-1.0, p_prev2);
    }

    try
    {
      ti.advance_one_timestep();
    }
    catch(...)
    {
      summary.status = "BLOWUP@" + std::to_string(step);
      break;
    }

    double const t_cur = ti.get_time();
    double       l2_J = 0.0, linf_J = 0.0;
    split_op->compute_volume_error_norms(ti.get_displacement(), l2_J, linf_J);
    if(not std::isfinite(l2_J) or l2_J > 1.e4)
    {
      summary.status = "BLOWUP@" + std::to_string(step);
      break;
    }

    if constexpr(dim == 2)
    {
      if(not vtu_dir.empty() and (step % std::max(1u, vtu_every) == 0))
      {
        write_split_vtu_2d(vtu_dir,
                           step,
                           *mapping,
                           split_op->get_dof_handler_displacement(),
                           split_op->get_dof_handler_pressure(),
                           ti.get_displacement(),
                           ti.get_velocity(),
                           ti.get_pressure(),
                           p_star_snap,
                           mpi_comm);
      }
    }

    p_prev2 = p_prev;
    p_prev  = ti.get_pressure();

    if(not ts_csv.empty())
    {
      double eu = 0.0, ep = 0.0, lp = 0.0, lpb = 0.0, tip = 0.0;
      if(has_exact)
      {
        eu = split_op->compute_displacement_l2_error(ti.get_displacement(), *exact_u_fn, t_cur);
        split_op->compute_pressure_errors(ti.get_pressure(), *exact_p_fn, t_cur, true, ep, lp, lpb);
      }
      if constexpr(dim == 2)
      {
        if(case_name == "beam")
          tip = evaluate_point_uy_2d(*mapping,
                                     split_op->get_dof_handler_displacement(),
                                     ti.get_displacement(),
                                     dealii::Point<2>(4.0, 0.5),
                                     mpi_comm);
      }
      std::array<double, 3> rm = {0.0, 0.0, 0.0};
      if constexpr(dim == 2)
      {
        if(case_name == "robin_block")
        {
          ti.get_displacement().update_ghost_values();
          ti.get_velocity().update_ghost_values();
          ti.get_pressure().update_ghost_values();
          rm = robin_face_means_2d(*mapping,
                                   split_op->get_dof_handler_displacement(),
                                   ti.get_displacement(),
                                   ti.get_velocity(),
                                   0,
                                   split_op->get_dof_handler_pressure(),
                                   ti.get_pressure(),
                                   0,
                                   1,
                                   mpi_comm);
        }
      }
      if(is_rank0 and ts_file.is_open())
        ts_file << t_cur << "," << eu << "," << ep << "," << l2_J << "," << tip << "," << rm[0]
                << "," << rm[1] << "," << rm[2] << "\n";
    }
  }

  summary.solve_wall_s = dealii::Utilities::MPI::max(timer_solve.wall_time(), mpi_comm);
  summary.peak_rss_mb  = dealii::Utilities::MPI::max(get_peak_rss_mb(), mpi_comm);

  if(summary.status == "OK")
  {
    double const t_final  = ti.get_time();
    auto const   iters    = ti.get_average_iterations();
    summary.avg_newton_it = iters[0];
    summary.avg_mom_it    = iters[1];
    summary.avg_ppe_it    = iters[2];

    split_op->compute_volume_error_norms(ti.get_displacement(),
                                         summary.err_J_L2,
                                         summary.err_J_Linf);
    summary.err_divV_L2 =
      split_op->compute_velocity_divergence_l2_norm(ti.get_displacement(), ti.get_velocity());

    if(has_exact)
    {
      summary.err_u_L2 =
        split_op->compute_displacement_l2_error(ti.get_displacement(), *exact_u_fn, t_final);
      summary.err_v_L2 =
        split_op->compute_velocity_l2_error(ti.get_velocity(), *exact_v_fn, t_final);
      split_op->compute_pressure_errors(ti.get_pressure(),
                                        *exact_p_fn,
                                        t_final,
                                        true,
                                        summary.err_p_L2,
                                        summary.err_p_Linf,
                                        summary.err_p_bdry_Linf);
    }

    if(has_exact_traction)
    {
      summary.err_tr_L2 = compute_boundary_traction_l2_error<dim>(
        *mapping,
        split_op->get_dof_handler_displacement(),
        split_op->get_dof_handler_pressure(),
        ti.get_displacement(),
        ti.get_pressure(),
        mu,
        [&](dealii::Point<dim> const & X, dealii::Tensor<1, dim> const & N) {
          return exact_tr_fn(X, N, t_final);
        },
        tr_dirichlet_only,
        dirichlet_bids,
        mpi_comm);
    }

    if constexpr(dim == 2)
    {
      if(case_name == "beam")
      {
        summary.tip_uy = evaluate_point_uy_2d(*mapping,
                                              split_op->get_dof_handler_displacement(),
                                              ti.get_displacement(),
                                              dealii::Point<2>(4.0, 0.5),
                                              mpi_comm);
      }

      if(case_name == "disk")
      {
        auto const le = compute_angular_momentum_and_energy_2d(*mapping,
                                                               split_op->get_dof_handler_displacement(),
                                                               0,
                                                               ti.get_displacement(),
                                                               ti.get_velocity(),
                                                               rho0,
                                                               mu,
                                                               deg_u + 2,
                                                               mpi_comm);
        summary.ang_mom_drift = std::abs(le.first - L0) / std::abs(L0);
        summary.energy_drift  = (le.second - E0) / E0;
      }

      if(not field_csv.empty())
      {
        AssertThrow(dealii::Utilities::MPI::n_mpi_processes(mpi_comm) == 1,
                    dealii::ExcMessage("FieldExportCSV requires 1 MPI process."));
        ti.get_displacement().update_ghost_values();
        ti.get_pressure().update_ghost_values();
        write_field_export_2d(field_csv,
                              *mapping,
                              split_op->get_dof_handler_displacement(),
                              0,
                              ti.get_displacement(),
                              split_op->get_dof_handler_pressure(),
                              0,
                              ti.get_pressure(),
                              case_name == "robin_block" ? 1 : -1,
                              deg_u + 2);
      }

      if(case_name == "robin_block" and not modal_csv.empty())
      {
        AssertThrow(dealii::Utilities::MPI::n_mpi_processes(mpi_comm) == 1,
                    dealii::ExcMessage("ModalMatrixOutputCSV requires 1 MPI process."));
        export_robin_modal_matrix(modal_csv,
                                  *split_op,
                                  ti.get_displacement(),
                                  ti.get_velocity(),
                                  ti.get_pressure(),
                                  dt,
                                  t_final + dt,
                                  c1,
                                  c0_dtstar > 0.0 ?
                                    c0 * std::min(1.0, (dt / c0_dtstar) * (dt / c0_dtstar)) :
                                    c0,
                                  modal_eps,
                                  modal_passes);
      }
    }
  }

  return summary;
}

void
print_summary_and_csv(PTree const & pt, StudySummary const & s, MPI_Comm const & mpi_comm)
{
  if(dealii::Utilities::MPI::this_mpi_process(mpi_comm) != 0)
    return;

  unsigned int const ku        = pt.get<unsigned int>("Degree", 2);
  std::string const  p_deg_str = pt.get<std::string>("PressureDegree", "MixedOrder");
  unsigned int const kp        = (p_deg_str == "EqualOrder") ? ku : std::max(1u, ku - 1);
  unsigned int const ref       = pt.get<unsigned int>("RefineSpace", 2);
  unsigned int const bdf       = pt.get<unsigned int>("BDFOrder", 2);
  double const       dt        = pt.get<double>("TimeStepSize", 0.01);
  double const       mu        = pt.get<double>("Mu", 4.0);
  double const       alpha_aug = pt.get<double>("AugmentedLagrangianFactor", 10.0);
  double const       c1        = pt.get<double>("LerayFactor", bdf == 1 ? 1.0 : 0.75);
  double const       c0        = pt.get<double>("VolumePenaltyFactor", bdf == 1 ? 0.5 : 0.25);
  double const       gd        = pt.get<double>("GradDivParameter", 0.0);
  bool const         iso_bc    = pt.get<bool>("IsochoricTractionBC", true);
  bool const         inc_hdot  = pt.get<bool>("IncludeGeometricRate", true);
  bool const         leray_h   = pt.get<bool>("LerayUseBDFHistory", false);
  std::string const  cof_str   = pt.get<std::string>("CofactorTreatment", "Implicit");
  auto const divpe = parse_divpe(pt.get<std::string>("StressDivergenceRecovery", "ProjectedC0"));

  std::cout << std::scientific << std::setprecision(6) << "[SPLIT_SUMMARY] status=" << s.status
            << " dofs_u=" << s.n_dofs_u << " dofs_p=" << s.n_dofs_p
            << " setup_wall_s=" << s.setup_wall_s << " solve_wall_s=" << s.solve_wall_s
            << " peak_rss_mb=" << s.peak_rss_mb << " avg_newton=" << s.avg_newton_it
            << " avg_mom_it=" << s.avg_mom_it << " avg_ppe_it=" << s.avg_ppe_it
            << " err_u_L2=" << s.err_u_L2 << " err_v_L2=" << s.err_v_L2
            << " err_p_L2=" << s.err_p_L2 << " err_p_Linf=" << s.err_p_Linf
            << " err_p_bdry_Linf=" << s.err_p_bdry_Linf << " err_tr_L2=" << s.err_tr_L2
            << " err_J_L2=" << s.err_J_L2 << " err_J_Linf=" << s.err_J_Linf
            << " err_divV_L2=" << s.err_divV_L2 << " tip_uy=" << s.tip_uy
            << " ang_mom_drift=" << s.ang_mom_drift << " energy_drift=" << s.energy_drift
            << std::endl;

  std::string const summary_json = pt.get<std::string>("SummaryJSON", "");
  if(not summary_json.empty())
  {
    std::filesystem::create_directories(std::filesystem::path(summary_json).parent_path());
    std::ofstream jf(summary_json);
    jf << std::scientific << std::setprecision(8) << "{\n"
       << "  \"status\": \"" << s.status << "\",\n"
       << "  \"dt\": " << dt << ",\n"
       << "  \"ku\": " << ku << ",\n"
       << "  \"kp\": " << kp << ",\n"
       << "  \"ref\": " << ref << ",\n"
       << "  \"bdf\": " << bdf << ",\n"
       << "  \"bc\": \"" << (iso_bc ? "isochoric" : "naive") << "\",\n"
       << "  \"divpe\": \"" << divpe_short_name(divpe) << "\",\n"
       << "  \"leray\": \"" << (leray_h ? "today_hist" : "current") << "\",\n"
       << "  \"c1\": " << c1 << ",\n"
       << "  \"c0\": " << c0 << ",\n"
       << "  \"beta\": " << (alpha_aug * mu) << ",\n"
       << "  \"gd\": " << gd << ",\n"
       << "  \"cof\": \"" << (cof_str == "Extrapolated" ? "extrapolated" : "implicit") << "\",\n"
       << "  \"hdot\": " << (inc_hdot ? 1 : 0) << ",\n"
       << "  \"dofs_u\": " << s.n_dofs_u << ",\n"
       << "  \"dofs_p\": " << s.n_dofs_p << ",\n"
       << "  \"setup_wall_s\": " << s.setup_wall_s << ",\n"
       << "  \"solve_wall_s\": " << s.solve_wall_s << ",\n"
       << "  \"peak_rss_mb\": " << s.peak_rss_mb << ",\n"
       << "  \"avg_newton_it\": " << s.avg_newton_it << ",\n"
       << "  \"avg_mom_it\": " << s.avg_mom_it << ",\n"
       << "  \"avg_ppe_it\": " << s.avg_ppe_it << ",\n"
       << "  \"err_u_L2\": " << s.err_u_L2 << ",\n"
       << "  \"err_v_L2\": " << s.err_v_L2 << ",\n"
       << "  \"err_p_L2\": " << s.err_p_L2 << ",\n"
       << "  \"err_p_Linf\": " << s.err_p_Linf << ",\n"
       << "  \"err_p_bdry_Linf\": " << s.err_p_bdry_Linf << ",\n"
       << "  \"err_tr_L2\": " << s.err_tr_L2 << ",\n"
       << "  \"err_J_L2\": " << s.err_J_L2 << ",\n"
       << "  \"err_J_Linf\": " << s.err_J_Linf << ",\n"
       << "  \"err_divV_L2\": " << s.err_divV_L2 << ",\n"
       << "  \"tip_uy\": " << s.tip_uy << ",\n"
       << "  \"ang_mom_drift\": " << s.ang_mom_drift << ",\n"
       << "  \"energy_drift\": " << s.energy_drift << "\n"
       << "}\n";
  }
}

} // namespace
} // namespace ExaDG

int
main(int argc, char ** argv)
{
  dealii::Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);

  std::string input_file = "input.json";
  for(int i = 1; i < argc; ++i)
  {
    std::string const arg(argv[i]);
    if(arg == "--input-file" and i + 1 < argc)
      input_file = argv[++i];
    else if(arg.rfind("--", 0) != 0)
      input_file = arg;
  }

  boost::property_tree::ptree pt;
  boost::property_tree::read_json(input_file, pt);

  std::string const  scheme = pt.get<std::string>("Scheme", "split");
  unsigned int const dim    = pt.get<unsigned int>("Dim", 2);

  ExaDG::StudySummary summary;
  if(scheme == "monolithic")
  {
    AssertThrow(dim == 2, dealii::ExcMessage("Monolithic mixed study supports Dim = 2."));
    summary = ExaDG::run_monolithic_mixed_2d(pt, MPI_COMM_WORLD);
  }
  else if(dim == 2)
  {
    summary = ExaDG::run_splitting_study<2>(pt, MPI_COMM_WORLD);
  }
  else if(dim == 3)
  {
    summary = ExaDG::run_splitting_study<3>(pt, MPI_COMM_WORLD);
  }
  else
  {
    AssertThrow(false, dealii::ExcMessage("Dim must be 2 or 3."));
  }

  ExaDG::print_summary_and_csv(pt, summary, MPI_COMM_WORLD);
  return 0;
}
