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

#ifndef APPLICATIONS_INCOMPRESSIBLE_NAVIER_STOKES_POLYMER_CONTRACTION_APPLICATION_H_
#define APPLICATIONS_INCOMPRESSIBLE_NAVIER_STOKES_POLYMER_CONTRACTION_APPLICATION_H_

// C/C++
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <memory>
#include <string>

// deal.II
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/fe/fe_simplex_p.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping_fe.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_tools.h>
#include <deal.II/grid/manifold_lib.h>
#include <deal.II/lac/full_matrix.h>
#include <deal.II/multigrid/mg_transfer_global_coarsening.h>

// ExaDG
#include <exadg/incompressible_navier_stokes/postprocessor/postprocessor.h>
#include <exadg/incompressible_navier_stokes/spatial_discretization/operator_coupled.h>
#include <exadg/incompressible_navier_stokes/spatial_discretization/operators/divergence_operator.h>
#include <exadg/incompressible_navier_stokes/spatial_discretization/operators/gradient_operator.h>

namespace ExaDG
{
namespace IncNS
{
/*
 * Smooth axisymmetric contraction profile R(x) along the x-axis:
 *   R(x) = R_out + 0.5 * (R_in - R_out) * (1 - tanh((x - x_center) / width))
 * Bijective Cartesian ChartManifold<3, 3> mapping the unit-radius reference
 * cylinder (x, Y, Z) with Y^2 + Z^2 <= 1 to (x, R(x) * Y, R(x) * Z).
 * Because the chart is purely Cartesian in (Y, Z), it has no polar axis
 * singularity along the centerline r = 0 and produces smooth high-order curved
 * tetrahedra across all nested geometric refinement levels for phMG.
 */
/*
 * Equiangular radial O-grid map sending a cross-section point (y0, z0) of
 * deal.II's unrefined 5-hex `subdivided_cylinder` ([-a, a]^2, a = 1/sqrt(2),
 * central square s <= 0.5 and four collar sectors 0.5 < s <= 1) smoothly onto
 * the unit disk Y^2 + Z^2 <= 1 with uniform angular spacing on s = 1.
 */
inline void
map_ogrid_square_to_unit_disk(double const y0, double const z0, double & Y, double & Z)
{
  constexpr double a  = dealii::numbers::SQRT1_2;
  double const     ay = std::abs(y0);
  double const     az = std::abs(z0);
  double const     s  = std::max(ay, az) / a;
  if(s <= 0.5 or s < 1.e-14)
  {
    Y = y0;
    Z = z0;
    return;
  }
  double const xi  = 2.0 * s - 1.0;
  double const yin = y0 / (2.0 * s);
  double const zin = z0 / (2.0 * s);
  double       th  = 0.0;
  if(ay >= az)
    th = (y0 >= 0.0) ? (dealii::numbers::PI_4 * (z0 / y0)) :
                       (dealii::numbers::PI + dealii::numbers::PI_4 * (z0 / y0));
  else
    th = (z0 >= 0.0) ? (dealii::numbers::PI_2 - dealii::numbers::PI_4 * (y0 / z0)) :
                       (-dealii::numbers::PI_2 - dealii::numbers::PI_4 * (y0 / z0));
  Y = (1.0 - xi) * yin + xi * std::cos(th);
  Z = (1.0 - xi) * zin + xi * std::sin(th);
}

/*
 * Bijective radial-transfinite ChartManifold<3, 3> mapping the 5-hex O-grid
 * reference cylinder (x, y0, z0) to either:
 *  - Smooth axisymmetric circular contraction:
 *      R(x) = R_out + 0.5*(R_in - R_out)*(1 - tanh((x - x_c)/w)), y_c(x) = 0;
 *  - Smooth 3D circular curved pipe:
 *      R(x) = R_in, y_c(x) = A_bend * cos^2(pi * x / (2 * L)),
 *    with flat x-orthogonal circular inlet/outlet disks at x = +-L and smooth
 *    3D curvature free of polar axis singularities across all phMG levels.
 */
template<int dim>
class ContractionManifold : public dealii::ChartManifold<dim, dim>
{
public:
  ContractionManifold(double const r_in_in,
                      double const r_out_in,
                      double const x_center_in,
                      double const width_in,
                      bool const   curved_pipe_in    = false,
                      double const half_length_in    = 2.0,
                      double const bend_amplitude_in = 0.0)
    : r_in(r_in_in),
      r_out(r_out_in),
      x_center(x_center_in),
      width(width_in),
      curved_pipe(curved_pipe_in),
      half_length(half_length_in),
      bend_amplitude(bend_amplitude_in)
  {
  }

  double
  radius(double const x) const
  {
    if(curved_pipe)
      return r_in;
    return r_out + 0.5 * (r_in - r_out) * (1.0 - std::tanh((x - x_center) / width));
  }

  double
  centerline_y(double const x) const
  {
    if(not curved_pipe or bend_amplitude == 0.0)
      return 0.0;
    double const c = std::cos(dealii::numbers::PI * x / (2.0 * half_length));
    return bend_amplitude * c * c;
  }

  double
  centerline_dy(double const x) const
  {
    if(not curved_pipe or bend_amplitude == 0.0)
      return 0.0;
    double const arg = dealii::numbers::PI * x / (2.0 * half_length);
    return -bend_amplitude * (dealii::numbers::PI / half_length) * std::cos(arg) * std::sin(arg);
  }

  dealii::Point<dim>
  pull_back(dealii::Point<dim> const & space_point) const override
  {
    double const       r  = radius(space_point[0]);
    double const       yc = centerline_y(space_point[0]);
    dealii::Point<dim> chart_point;
    chart_point[0] = space_point[0];
    if constexpr(dim == 3)
    {
      constexpr double a       = dealii::numbers::SQRT1_2;
      double const     Y       = (space_point[1] - yc) / r;
      double const     Z       = space_point[2] / r;
      double const     rho_hat = std::sqrt(Y * Y + Z * Z);
      if(rho_hat < 1.e-14)
      {
        chart_point[1] = 0.0;
        chart_point[2] = 0.0;
      }
      else
      {
        double const m_unit = std::max(std::abs(Y), std::abs(Z)) / rho_hat;
        double const r_sq   = a / m_unit;
        double       rho_0  = rho_hat;
        if(rho_hat > 0.5 * r_sq)
        {
          double const s = (rho_hat + 1.0 - r_sq) / (2.0 - r_sq);
          rho_0          = s * r_sq;
        }
        double const scale = rho_0 / rho_hat;
        chart_point[1]     = Y * scale;
        chart_point[2]     = Z * scale;
      }
    }
    else if constexpr(dim == 2)
    {
      chart_point[1] = (space_point[1] - yc) / r;
    }
    return chart_point;
  }

  dealii::Point<dim>
  push_forward(dealii::Point<dim> const & chart_point) const override
  {
    double const       r  = radius(chart_point[0]);
    double const       yc = centerline_y(chart_point[0]);
    dealii::Point<dim> space_point;
    space_point[0] = chart_point[0];
    if constexpr(dim == 3)
    {
      constexpr double a     = dealii::numbers::SQRT1_2;
      double const     y_ref = chart_point[1];
      double const     z_ref = chart_point[2];
      double const     rho_0 = std::sqrt(y_ref * y_ref + z_ref * z_ref);
      double           Y     = y_ref;
      double           Z     = z_ref;
      if(rho_0 > 1.e-14)
      {
        double const s = std::max(std::abs(y_ref), std::abs(z_ref)) / a;
        if(s > 0.5)
        {
          double const r_sq    = rho_0 / s;
          double const rho_hat = (1.0 - s) * r_sq + (2.0 * s - 1.0);
          double const scale   = rho_hat / rho_0;
          Y *= scale;
          Z *= scale;
        }
      }
      space_point[1] = yc + Y * r;
      space_point[2] = Z * r;
    }
    else if constexpr(dim == 2)
    {
      space_point[1] = yc + chart_point[1] * r;
    }
    return space_point;
  }

  dealii::Point<dim>
  push_forward_unit_disk(double const x, double const Y, double const Z) const
  {
    double const       r  = radius(x);
    double const       yc = centerline_y(x);
    dealii::Point<dim> p;
    p[0] = x;
    if constexpr(dim >= 2)
      p[1] = yc + r * Y;
    if constexpr(dim >= 3)
      p[2] = r * Z;
    return p;
  }

  std::unique_ptr<dealii::Manifold<dim>>
  clone() const override
  {
    return std::make_unique<ContractionManifold<dim>>(
      r_in, r_out, x_center, width, curved_pipe, half_length, bend_amplitude);
  }

private:
  double const r_in;
  double const r_out;
  double const x_center;
  double const width;
  bool const   curved_pipe;
  double const half_length;
  double const bend_amplitude;
};

/*
 * Branch-cut-free circular hull manifold for lateral boundary 0: pulls points
 * back to the unit reference cylinder, normalizes transverse direction onto the
 * exact unit circle Y^2 + Z^2 = 1, and maps back to physical space.
 */
template<int dim>
class TubeWallManifold : public dealii::Manifold<dim, dim>
{
public:
  explicit TubeWallManifold(ContractionManifold<dim> const & base_in) : base(base_in)
  {
  }

  std::unique_ptr<dealii::Manifold<dim, dim>>
  clone() const override
  {
    return std::make_unique<TubeWallManifold<dim>>(base);
  }

  dealii::Point<dim>
  get_new_point(dealii::ArrayView<dealii::Point<dim> const> const & surrounding_points,
                dealii::ArrayView<double const> const &             weights) const override
  {
    if constexpr(dim == 3)
    {
      double x  = 0.0;
      double cy = 0.0;
      double cz = 0.0;
      for(unsigned int i = 0; i < surrounding_points.size(); ++i)
      {
        double const r  = base.radius(surrounding_points[i][0]);
        double const yc = base.centerline_y(surrounding_points[i][0]);
        x += weights[i] * surrounding_points[i][0];
        cy += weights[i] * (surrounding_points[i][1] - yc) / r;
        cz += weights[i] * surrounding_points[i][2] / r;
      }
      double const nrm = std::sqrt(cy * cy + cz * cz);
      if(nrm > 1.e-14)
      {
        cy /= nrm;
        cz /= nrm;
      }
      return base.push_forward_unit_disk(x, cy, cz);
    }
    else
    {
      return base.get_new_point(surrounding_points, weights);
    }
  }

  void
  get_new_points(dealii::ArrayView<dealii::Point<dim> const> const & surrounding_points,
                 dealii::Table<2, double> const &                    weights,
                 dealii::ArrayView<dealii::Point<dim>>               new_points) const override
  {
    std::vector<double> row(surrounding_points.size());
    for(unsigned int k = 0; k < new_points.size(); ++k)
    {
      for(unsigned int i = 0; i < surrounding_points.size(); ++i)
        row[i] = weights(k, i);
      new_points[k] = get_new_point(surrounding_points, dealii::make_array_view(row));
    }
  }

private:
  ContractionManifold<dim> base;
};

template<int dim>
class InflowVelocityBC : public dealii::Function<dim>
{
public:
  InflowVelocityBC(double const u_max_in,
                   double const r_in_at_inlet_in,
                   double const ramp_time_in,
                   double const pulse_amp_in    = 0.0,
                   double const pulse_period_in = 1.0)
    : dealii::Function<dim>(dim, 0.0),
      u_max(u_max_in),
      r_in_at_inlet(r_in_at_inlet_in),
      ramp_time(ramp_time_in),
      pulse_amp(pulse_amp_in),
      pulse_period(pulse_period_in)
  {
  }

  double
  value(dealii::Point<dim> const & p, unsigned int const component = 0) const override
  {
    if(component != 0)
      return 0.0;

    double r2 = 0.0;
    for(unsigned int d = 1; d < dim; ++d)
      r2 += p[d] * p[d];

    double const profile = std::max(0.0, 1.0 - r2 / (r_in_at_inlet * r_in_at_inlet));
    double const t       = this->get_time();
    double       scale   = 1.0;
    if(ramp_time > 0.0 and t < ramp_time)
      scale = 0.5 * (1.0 - std::cos(dealii::numbers::PI * t / ramp_time));
    if(pulse_amp != 0.0 and pulse_period > 0.0)
      scale *= (1.0 + pulse_amp * std::sin(2.0 * dealii::numbers::PI * t / pulse_period));
    return u_max * scale * profile;
  }

private:
  double const u_max;
  double const r_in_at_inlet;
  double const ramp_time;
  double const pulse_amp;
  double const pulse_period;
};

/*
 * Postprocessor reporting inlet/outlet flow rates (mass conservation), mean
 * inlet pressure drop, and realized Carreau-Yasuda viscosity contrast
 * (nu_min, nu_max, nu_max / nu_min) on the final state.
 */
template<int dim, typename Number>
class PostProcessorPolymer : public PostProcessor<dim, Number>
{
public:
  typedef PostProcessor<dim, Number> Base;
  typedef typename Base::VectorType  VectorType;
  typedef typename Base::Operator    Operator;

  PostProcessorPolymer(PostProcessorData<dim> const &                 postprocessor_data,
                       MPI_Comm const &                               mpi_comm_in,
                       double const                                   nu_inf_in,
                       double const                                   nu_margin_in,
                       double const                                   kappa_in,
                       double const                                   lambda_in,
                       double const                                   a_in,
                       double const                                   n_in,
                       bool const                                     use_gnn_in,
                       double const                                   end_time_in,
                       bool const                                     steady_in,
                       bool const                                     measure_prolong_in,
                       Grid<dim> const *                              grid_in,
                       std::shared_ptr<BoundaryDescriptor<dim> const> bd_in,
                       ContractionManifold<dim> const                 manifold_in,
                       double const                                   half_length_in,
                       unsigned int const                             mapping_degree_coarse_in,
                       std::string const &                            save_solution_file_in,
                       std::string const &                            load_reference_file_in,
                       std::string const &                            load_frozen_state_file_in)
    : Base(postprocessor_data, mpi_comm_in),
      nu_inf(nu_inf_in),
      nu_margin(nu_margin_in),
      kappa(kappa_in),
      lambda(lambda_in),
      a_param(a_in),
      n_param(n_in),
      use_gnn(use_gnn_in),
      end_time(end_time_in),
      steady(steady_in),
      measure_prolong(measure_prolong_in),
      grid_ptr(grid_in),
      bd_ptr(bd_in),
      tube_manifold(manifold_in),
      half_length(half_length_in),
      mapping_degree_coarse(mapping_degree_coarse_in),
      save_solution_file(save_solution_file_in),
      load_reference_file(load_reference_file_in),
      load_frozen_state_file(load_frozen_state_file_in),
      pcout(std::cout, dealii::Utilities::MPI::this_mpi_process(mpi_comm_in) == 0)
  {
  }

  void
  setup(Operator const & pde_operator, bool const restarted_simulation) override
  {
    Base::setup(pde_operator, restarted_simulation);
    op_ptr = &pde_operator;
  }

  void
  do_postprocessing(VectorType const &     velocity,
                    VectorType const &     pressure,
                    double const           time             = 0.0,
                    types::time_step const time_step_number = numbers::steady_timestep) override
  {
    Base::do_postprocessing(velocity, pressure, time, time_step_number);

    bool const is_final = (steady and time_step_number == numbers::steady_timestep) or
                          (not steady and time >= end_time - 1e-12);
    if(not is_final or op_ptr == nullptr)
      return;

    auto rank_file = [&](std::string const & prefix) {
      return prefix + ".rank" +
             std::to_string(dealii::Utilities::MPI::this_mpi_process(this->mpi_comm)) + ".bin";
    };

    if(not save_solution_file.empty())
    {
      std::ofstream out(rank_file(save_solution_file), std::ios::binary);
      AssertThrow(out.good(),
                  dealii::ExcMessage("Cannot open SaveSolutionFile for writing: " +
                                     rank_file(save_solution_file)));
      std::size_t const nu = velocity.locally_owned_size();
      std::size_t const np = pressure.locally_owned_size();
      out.write(reinterpret_cast<char const *>(&nu), sizeof(std::size_t));
      out.write(reinterpret_cast<char const *>(&np), sizeof(std::size_t));
      out.write(reinterpret_cast<char const *>(velocity.begin()), nu * sizeof(Number));
      out.write(reinterpret_cast<char const *>(pressure.begin()), np * sizeof(Number));
    }

    if(not load_frozen_state_file.empty() and not frozen_bench_done)
    {
      frozen_bench_done = true;
      auto * coupled_op =
        dynamic_cast<OperatorCoupled<dim, Number> *>(const_cast<Operator *>(op_ptr));
      AssertThrow(coupled_op != nullptr,
                  dealii::ExcMessage("LoadFrozenStateFile requires BDFCoupledSolution."));

      dealii::LinearAlgebra::distributed::BlockVector<Number> state(2);
      op_ptr->initialize_vector_velocity(state.block(0));
      op_ptr->initialize_vector_pressure(state.block(1));
      state.collect_sizes();

      std::ifstream in(rank_file(load_frozen_state_file), std::ios::binary);
      AssertThrow(in.good(),
                  dealii::ExcMessage("Cannot open LoadFrozenStateFile for reading: " +
                                     rank_file(load_frozen_state_file)));
      std::size_t nu = 0, np = 0;
      in.read(reinterpret_cast<char *>(&nu), sizeof(std::size_t));
      in.read(reinterpret_cast<char *>(&np), sizeof(std::size_t));
      AssertDimension(nu, state.block(0).locally_owned_size());
      AssertDimension(np, state.block(1).locally_owned_size());
      in.read(reinterpret_cast<char *>(state.block(0).begin()), nu * sizeof(Number));
      in.read(reinterpret_cast<char *>(state.block(1).begin()), np * sizeof(Number));

      VectorType rhs_zero;
      op_ptr->initialize_vector_velocity(rhs_zero);
      rhs_zero = 0.0;

      auto const [n_lin, t_upd, t_slv, inc_norm] =
        coupled_op->solve_frozen_newton_step(state, rhs_zero, time, 0.0);
      pcout << std::endl
            << "Frozen Jacobian linear solve:" << std::endl
            << "  Frozen linear iterations:     " << n_lin << std::endl
            << "  Frozen prec update time (s):  " << std::scientific << std::setprecision(6)
            << t_upd << std::endl
            << "  Frozen linear solve time (s): " << t_slv << std::endl
            << "  Frozen increment ||dx||_2:    " << inc_norm << std::endl;
    }

    if(measure_prolong and not prolong_measured and grid_ptr != nullptr and
       not grid_ptr->coarse_triangulations.empty())
    {
      prolong_measured = true;
      run_prolongation_divergence_check(*op_ptr);
    }

    auto const & dof_u   = op_ptr->get_dof_handler_u();
    auto const & dof_p   = op_ptr->get_dof_handler_p();
    auto const & mapping = op_ptr->get_mapping();
    auto const & fe_u    = dof_u.get_fe();
    auto const & fe_p    = dof_p.get_fe();

    VectorType vel_ghosted;
    vel_ghosted.reinit(velocity);
    vel_ghosted.copy_locally_owned_data_from(velocity);
    vel_ghosted.update_ghost_values();

    VectorType pres_ghosted;
    pres_ghosted.reinit(pressure);
    pres_ghosted.copy_locally_owned_data_from(pressure);
    pres_ghosted.update_ghost_values();

    dealii::QGaussSimplex<dim>     quad_cell(fe_u.degree + 1);
    dealii::QGaussSimplex<dim - 1> quad_face(fe_u.degree + 1);

    dealii::FEValues<dim>     fe_val_u(*mapping,
                                   fe_u,
                                   quad_cell,
                                   dealii::update_gradients | dealii::update_JxW_values);
    dealii::FEFaceValues<dim> fe_face_u(*mapping,
                                        fe_u,
                                        quad_face,
                                        dealii::update_values | dealii::update_normal_vectors |
                                          dealii::update_JxW_values);
    dealii::FEFaceValues<dim> fe_face_p(*mapping,
                                        fe_p,
                                        quad_face,
                                        dealii::update_values | dealii::update_JxW_values);

    dealii::FEValuesExtractors::Vector const vel_extractor(0);

    double q_in_local     = 0.0;
    double q_out_local    = 0.0;
    double area_in_local  = 0.0;
    double p_in_int_local = 0.0;
    double div_l2_sq      = 0.0;
    double u_l2_sq        = 0.0;
    double nu_min_local   = std::numeric_limits<double>::max();
    double nu_max_local   = 0.0;
    double gdot_max_local = 0.0;

    dealii::FEValues<dim>               fe_val_u_val(*mapping,
                                       fe_u,
                                       quad_cell,
                                       dealii::update_values | dealii::update_JxW_values);
    std::vector<dealii::Tensor<1, dim>> val_u_cell(quad_cell.size());
    std::vector<dealii::Tensor<2, dim>> grad_u(quad_cell.size());
    std::vector<dealii::Tensor<1, dim>> val_u_face(quad_face.size());
    std::vector<Number>                 val_p_face(quad_face.size());

    auto cell_p = dof_p.begin_active();
    for(auto const & cell_u : dof_u.active_cell_iterators())
    {
      if(cell_u->is_locally_owned())
      {
        fe_val_u_val.reinit(cell_u);
        fe_val_u_val[vel_extractor].get_function_values(vel_ghosted, val_u_cell);
        fe_val_u.reinit(cell_u);
        fe_val_u[vel_extractor].get_function_gradients(vel_ghosted, grad_u);

        for(unsigned int q = 0; q < quad_cell.size(); ++q)
        {
          u_l2_sq += (val_u_cell[q] * val_u_cell[q]) * fe_val_u.JxW(q);
          double const div_u = dealii::trace(grad_u[q]);
          div_l2_sq += div_u * div_u * fe_val_u.JxW(q);

          dealii::SymmetricTensor<2, dim> sym_grad;
          for(unsigned int i = 0; i < dim; ++i)
            for(unsigned int j = i; j < dim; ++j)
              sym_grad[i][j] = 0.5 * (grad_u[q][i][j] + grad_u[q][j][i]);

          double const gdot = std::sqrt(2.0 * (sym_grad * sym_grad));
          gdot_max_local    = std::max(gdot_max_local, gdot);

          double nu = nu_inf;
          if(use_gnn)
            nu = nu_inf + nu_margin * std::pow(kappa + std::pow(lambda * gdot, a_param),
                                               (n_param - 1.0) / a_param);
          nu_min_local = std::min(nu_min_local, nu);
          nu_max_local = std::max(nu_max_local, nu);
        }

        for(unsigned int f = 0; f < cell_u->n_faces(); ++f)
        {
          if(cell_u->face(f)->at_boundary())
          {
            auto const bid = cell_u->face(f)->boundary_id();
            if(bid == 1 or bid == 2)
            {
              fe_face_u.reinit(cell_u, f);
              fe_face_u[vel_extractor].get_function_values(vel_ghosted, val_u_face);
              if(bid == 1)
              {
                fe_face_p.reinit(cell_p, f);
                fe_face_p.get_function_values(pres_ghosted, val_p_face);
              }
              for(unsigned int q = 0; q < quad_face.size(); ++q)
              {
                double const flux = (val_u_face[q] * fe_face_u.normal_vector(q)) * fe_face_u.JxW(q);
                if(bid == 1)
                {
                  q_in_local += flux;
                  area_in_local += fe_face_u.JxW(q);
                  p_in_int_local += val_p_face[q] * fe_face_p.JxW(q);
                }
                else
                {
                  q_out_local += flux;
                }
              }
            }
          }
        }
      }
      ++cell_p;
    }

    double const q_in     = dealii::Utilities::MPI::sum(q_in_local, this->mpi_comm);
    double const q_out    = dealii::Utilities::MPI::sum(q_out_local, this->mpi_comm);
    double const area_in  = dealii::Utilities::MPI::sum(area_in_local, this->mpi_comm);
    double const p_in_int = dealii::Utilities::MPI::sum(p_in_int_local, this->mpi_comm);
    double const div_l2   = std::sqrt(dealii::Utilities::MPI::sum(div_l2_sq, this->mpi_comm));
    double const u_l2     = std::sqrt(dealii::Utilities::MPI::sum(u_l2_sq, this->mpi_comm));
    double const nu_min   = dealii::Utilities::MPI::min(nu_min_local, this->mpi_comm);
    double const nu_max   = dealii::Utilities::MPI::max(nu_max_local, this->mpi_comm);
    double const gdot_max = dealii::Utilities::MPI::max(gdot_max_local, this->mpi_comm);

    double const mass_err_rel =
      (std::abs(q_in) > 0.0) ? std::abs(q_in + q_out) / std::abs(q_in) : 0.0;
    double const p_in_avg = (area_in > 0.0) ? p_in_int / area_in : 0.0;
    double const nu_ratio = (nu_min > 0.0) ? nu_max / nu_min : 1.0;

    // Also evaluate discrete continuity residual ||B_h u - b_h||_2 on ALL schemes!
    VectorType disc_div_p;
    op_ptr->initialize_vector_pressure(disc_div_p);
    op_ptr->evaluate_velocity_divergence_term(disc_div_p, velocity, time);
    double const disc_div_l2 = disc_div_p.l2_norm();

    if(not load_reference_file.empty())
    {
      VectorType u_ref, p_ref;
      op_ptr->initialize_vector_velocity(u_ref);
      op_ptr->initialize_vector_pressure(p_ref);
      std::ifstream in(rank_file(load_reference_file), std::ios::binary);
      AssertThrow(in.good(),
                  dealii::ExcMessage("Cannot open LoadReferenceSolutionFile for reading: " +
                                     rank_file(load_reference_file)));
      std::size_t nu = 0, np = 0;
      in.read(reinterpret_cast<char *>(&nu), sizeof(std::size_t));
      in.read(reinterpret_cast<char *>(&np), sizeof(std::size_t));
      AssertDimension(nu, u_ref.locally_owned_size());
      AssertDimension(np, p_ref.locally_owned_size());
      in.read(reinterpret_cast<char *>(u_ref.begin()), nu * sizeof(Number));
      in.read(reinterpret_cast<char *>(p_ref.begin()), np * sizeof(Number));

      VectorType u_diff(velocity), p_diff(pressure);
      u_diff -= u_ref;
      p_diff -= p_ref;
      u_diff.update_ghost_values();
      u_ref.update_ghost_values();
      p_diff.update_ghost_values();
      p_ref.update_ghost_values();

      dealii::FEValues<dim>               fe_val_p_cell(*mapping,
                                          fe_p,
                                          quad_cell,
                                          dealii::update_values | dealii::update_JxW_values);
      std::vector<dealii::Tensor<1, dim>> val_du(quad_cell.size()), val_ur(quad_cell.size());
      std::vector<Number>                 val_dp(quad_cell.size()), val_pr(quad_cell.size());
      double                              du_sq = 0.0, ur_sq = 0.0, dp_sq = 0.0, pr_sq = 0.0;
      auto                                cp_it = dof_p.begin_active();
      for(auto const & cu_it : dof_u.active_cell_iterators())
      {
        if(cu_it->is_locally_owned())
        {
          fe_val_u_val.reinit(cu_it);
          fe_val_u_val[vel_extractor].get_function_values(u_diff, val_du);
          fe_val_u_val[vel_extractor].get_function_values(u_ref, val_ur);
          fe_val_p_cell.reinit(cp_it);
          fe_val_p_cell.get_function_values(p_diff, val_dp);
          fe_val_p_cell.get_function_values(p_ref, val_pr);
          for(unsigned int q = 0; q < quad_cell.size(); ++q)
          {
            du_sq += (val_du[q] * val_du[q]) * fe_val_u_val.JxW(q);
            ur_sq += (val_ur[q] * val_ur[q]) * fe_val_u_val.JxW(q);
            dp_sq += double(val_dp[q]) * double(val_dp[q]) * fe_val_p_cell.JxW(q);
            pr_sq += double(val_pr[q]) * double(val_pr[q]) * fe_val_p_cell.JxW(q);
          }
        }
        ++cp_it;
      }
      double const du_l2 = std::sqrt(dealii::Utilities::MPI::sum(du_sq, this->mpi_comm));
      double const ur_l2 = std::sqrt(dealii::Utilities::MPI::sum(ur_sq, this->mpi_comm));
      double const dp_l2 = std::sqrt(dealii::Utilities::MPI::sum(dp_sq, this->mpi_comm));
      double const pr_l2 = std::sqrt(dealii::Utilities::MPI::sum(pr_sq, this->mpi_comm));
      pcout << std::endl
            << "Reference field comparison:" << std::endl
            << "  Rel L2 field err ||u-u_ref||/||u_ref||: " << std::scientific
            << std::setprecision(6) << (du_l2 / std::max(ur_l2, 1e-30)) << std::endl
            << "  Rel L2 field err ||p-p_ref||/||p_ref||: " << (dp_l2 / std::max(pr_l2, 1e-30))
            << std::endl;
    }

    pcout << std::endl
          << "Polymer contraction diagnostics (t = " << std::scientific << std::setprecision(6)
          << time << "):" << std::endl
          << "  Flow rate inlet  (Q_in):      " << q_in << std::endl
          << "  Flow rate outlet (Q_out):     " << q_out << std::endl
          << "  Relative mass error:          " << mass_err_rel << std::endl
          << "  Mean inlet pressure (dp):     " << p_in_avg << std::endl
          << "  Velocity ||u||_L2:            " << u_l2 << std::endl
          << "  Broken ||div u||_L2:          " << div_l2 << std::endl
          << "  Discrete ||B u - b||_2:       " << disc_div_l2 << std::endl
          << "  Max shear rate (gdot_max):    " << gdot_max << std::endl
          << "  Realized viscosity min:       " << nu_min << std::endl
          << "  Realized viscosity max:       " << nu_max << std::endl
          << "  Realized viscosity contrast:  " << nu_ratio << std::endl;
  }

private:
  void
  run_prolongation_divergence_check(Operator const & pde_operator)
  {
    if constexpr(dim == 3)
    {
      auto const &       fine_tria   = *grid_ptr->triangulation;
      auto const &       coarse_tria = *grid_ptr->coarse_triangulations.back();
      auto const &       fine_map    = *pde_operator.get_mapping();
      unsigned int const deg_u       = pde_operator.get_dof_handler_u().get_fe().degree;

      dealii::FE_SimplexP<dim>    fe_map_c(mapping_degree_coarse);
      dealii::MappingFE<dim, dim> coarse_map(fe_map_c);

      dealii::FESystem<dim>      fe_c1(dealii::FE_SimplexDGP<dim>(1), dim);
      dealii::FE_SimplexDGP<dim> fe_pc1(1);
      dealii::FESystem<dim>      fe_f1(dealii::FE_SimplexDGP<dim>(1), dim);

      dealii::DoFHandler<dim> dof_c1(coarse_tria);
      dealii::DoFHandler<dim> dof_pc1(coarse_tria);
      dealii::DoFHandler<dim> dof_f1(fine_tria);
      dof_c1.distribute_dofs(fe_c1);
      dof_pc1.distribute_dofs(fe_pc1);
      dof_f1.distribute_dofs(fe_f1);

      dealii::AffineConstraints<Number> empty_c;
      empty_c.close();

      // Build coarse MatrixFree + Divergence/Gradient operators to project onto ker(B_{2h})
      MatrixFreeData<dim, Number> mf_data_c;
      mf_data_c.data.tasks_parallel_scheme = dealii::MatrixFree<dim, Number>::AdditionalData::none;
      mf_data_c.append_mapping_flags(Operators::DivergenceKernel<dim, Number>::get_mapping_flags());
      mf_data_c.append_mapping_flags(Operators::GradientKernel<dim, Number>::get_mapping_flags());
      mf_data_c.insert_dof_handler(&dof_c1, "u_c");
      mf_data_c.insert_dof_handler(&dof_pc1, "p_c");
      mf_data_c.insert_constraint(&empty_c, "u_c");
      mf_data_c.insert_constraint(&empty_c, "p_c");
      mf_data_c.insert_quadrature(dealii::QGaussSimplex<dim>(2), "q_c");

      dealii::MatrixFree<dim, Number> mf_c;
      mf_c.reinit(coarse_map,
                  mf_data_c.get_dof_handler_vector(),
                  mf_data_c.get_constraint_vector(),
                  mf_data_c.get_quadrature_vector(),
                  mf_data_c.data);

      DivergenceOperatorData<dim> div_data_c;
      div_data_c.dof_index_velocity = 0;
      div_data_c.dof_index_pressure = 1;
      div_data_c.quad_index         = 0;
      div_data_c.bc                 = bd_ptr->velocity;
      DivergenceOperator<dim, Number> div_op_c;
      div_op_c.initialize(mf_c, div_data_c);

      GradientOperatorData<dim> grad_data_c;
      grad_data_c.dof_index_velocity = 0;
      grad_data_c.dof_index_pressure = 1;
      grad_data_c.quad_index         = 0;
      grad_data_c.bc                 = bd_ptr->pressure;
      GradientOperator<dim, Number> grad_op_c;
      grad_op_c.initialize(mf_c, grad_data_c);

      VectorType u_c1, u_f1, u_fk;
      mf_c.initialize_dof_vector(u_c1, 0);
      u_f1.reinit(dof_f1.locally_owned_dofs(), this->mpi_comm);
      pde_operator.initialize_vector_velocity(u_fk);

      // Exact solenoidal bubble w(x) = curl(phi, 0.5*phi, 0) vanishing on dOmega
      auto eval_solenoidal = [&](dealii::Point<dim> const & x) {
        double const R   = tube_manifold.radius(x[0]);
        double const yc  = tube_manifold.centerline_y(x[0]);
        double const dyc = tube_manifold.centerline_dy(x[0]);
        double const dy  = x[1] - yc;
        double const dz  = x[2];
        double const xi  = (dy * dy + dz * dz) / (R * R);

        dealii::Tensor<1, dim> w;
        if(xi >= 1.0 or std::abs(x[0]) >= half_length)
          return w;

        double const k_ax = dealii::numbers::PI / (2.0 * half_length);
        double const cx   = std::cos(k_ax * x[0]);
        double const sx   = std::sin(k_ax * x[0]);
        double const ax   = cx * cx;
        double const dax  = -2.0 * k_ax * cx * sx;
        double const bub  = (1.0 - xi) * (1.0 - xi);
        double const dbub = -2.0 * (1.0 - xi);

        // dR/dx for contraction (0 for pipe)
        double const dxi_dx = -2.0 * dy * dyc / (R * R);
        double const dxi_dy = 2.0 * dy / (R * R);
        double const dxi_dz = 2.0 * dz / (R * R);

        double const dphi_dx = dax * bub + ax * dbub * dxi_dx;
        double const dphi_dy = ax * dbub * dxi_dy;
        double const dphi_dz = ax * dbub * dxi_dz;

        // psi = (phi, 0.5*phi, 0) => curl(psi) = (-0.5*dphi_dz, dphi_dz, 0.5*dphi_dx - dphi_dy)
        w[0] = -0.5 * dphi_dz;
        w[1] = dphi_dz;
        w[2] = 0.5 * dphi_dx - dphi_dy;
        return w;
      };

      // Cellwise L2 projection onto coarse V_{2h}^{(1)}
      dealii::QGaussSimplex<dim> quad_c(3);
      dealii::FEValues<dim>      fe_val_c(coarse_map,
                                     fe_c1,
                                     quad_c,
                                     dealii::update_values | dealii::update_gradients |
                                       dealii::update_quadrature_points |
                                       dealii::update_JxW_values);
      unsigned int const         n_dofs_c = fe_c1.n_dofs_per_cell();
      dealii::FullMatrix<double> M_loc(n_dofs_c, n_dofs_c), M_inv(n_dofs_c, n_dofs_c);
      dealii::Vector<double>     rhs_loc(n_dofs_c), sol_loc(n_dofs_c);
      std::vector<dealii::types::global_dof_index> dofs_loc(n_dofs_c);
      dealii::FEValuesExtractors::Vector const     vel_ex(0);

      double u_c_sq = 0.0, div_c_sq = 0.0;
      for(auto const & cell : dof_c1.active_cell_iterators())
      {
        if(not cell->is_locally_owned())
          continue;
        fe_val_c.reinit(cell);
        M_loc   = 0.0;
        rhs_loc = 0.0;
        for(unsigned int q = 0; q < quad_c.size(); ++q)
        {
          auto const   w_q = eval_solenoidal(fe_val_c.quadrature_point(q));
          double const jxw = fe_val_c.JxW(q);
          for(unsigned int i = 0; i < n_dofs_c; ++i)
          {
            auto const phi_i = fe_val_c[vel_ex].value(i, q);
            rhs_loc[i] += (w_q * phi_i) * jxw;
            for(unsigned int j = 0; j < n_dofs_c; ++j)
              M_loc(i, j) += (phi_i * fe_val_c[vel_ex].value(j, q)) * jxw;
          }
        }
        M_inv = M_loc;
        M_inv.gauss_jordan();
        M_inv.vmult(sol_loc, rhs_loc);

        cell->get_dof_indices(dofs_loc);
        for(unsigned int i = 0; i < n_dofs_c; ++i)
          u_c1[dofs_loc[i]] = sol_loc[i];

        for(unsigned int q = 0; q < quad_c.size(); ++q)
        {
          dealii::Tensor<1, dim> u_q;
          double                 div_q = 0.0;
          for(unsigned int i = 0; i < n_dofs_c; ++i)
          {
            u_q += sol_loc[i] * fe_val_c[vel_ex].value(i, q);
            div_q += sol_loc[i] * fe_val_c[vel_ex].divergence(i, q);
          }
          u_c_sq += (u_q * u_q) * fe_val_c.JxW(q);
          div_c_sq += div_q * div_q * fe_val_c.JxW(q);
        }
      }
      u_c1.compress(dealii::VectorOperation::insert);

      // Precompute coarse cellwise M_{p,2h}^{-1} and project u_c1 onto discrete ker(B_{2h})
      unsigned int const                                        npc_dofs = fe_pc1.n_dofs_per_cell();
      dealii::FEValues<dim>                                     fe_val_pc(coarse_map,
                                      fe_pc1,
                                      quad_c,
                                      dealii::update_values | dealii::update_JxW_values);
      std::vector<dealii::FullMatrix<double>>                   Mpc_inv_vec;
      std::vector<std::vector<dealii::types::global_dof_index>> pc_dof_idx_vec;
      for(auto const & cell_p : dof_pc1.active_cell_iterators())
      {
        if(not cell_p->is_locally_owned())
          continue;
        fe_val_pc.reinit(cell_p);
        dealii::FullMatrix<double> Mpc(npc_dofs, npc_dofs);
        for(unsigned int q = 0; q < quad_c.size(); ++q)
          for(unsigned int i = 0; i < npc_dofs; ++i)
            for(unsigned int j = 0; j < npc_dofs; ++j)
              Mpc(i, j) +=
                fe_val_pc.shape_value(i, q) * fe_val_pc.shape_value(j, q) * fe_val_pc.JxW(q);
        Mpc.gauss_jordan();
        Mpc_inv_vec.push_back(Mpc);
        std::vector<dealii::types::global_dof_index> idx(npc_dofs);
        cell_p->get_dof_indices(idx);
        pc_dof_idx_vec.push_back(idx);
      }

      auto apply_Mpc_inv = [&](VectorType & dst_p, VectorType const & src_p) {
        dst_p = 0.0;
        dealii::Vector<double> loc_in(npc_dofs), loc_out(npc_dofs);
        for(std::size_t c = 0; c < Mpc_inv_vec.size(); ++c)
        {
          for(unsigned int i = 0; i < npc_dofs; ++i)
            loc_in[i] = src_p[pc_dof_idx_vec[c][i]];
          Mpc_inv_vec[c].vmult(loc_out, loc_in);
          for(unsigned int i = 0; i < npc_dofs; ++i)
            dst_p[pc_dof_idx_vec[c][i]] = loc_out[i];
        }
      };

      VectorType bp_c, mp_bp_c, gu_c;
      mf_c.initialize_dof_vector(bp_c, 1);
      mf_c.initialize_dof_vector(mp_bp_c, 1);
      mf_c.initialize_dof_vector(gu_c, 0);

      div_op_c.apply(bp_c, u_c1);
      apply_Mpc_inv(mp_bp_c, bp_c);
      grad_op_c.apply(gu_c, mp_bp_c);
      double const bt_sgn    = ((u_c1 * gu_c) >= 0.0) ? 1.0 : -1.0;
      double const gamma_ker = 1.0e5;

      auto apply_A_ker = [&](VectorType & dst_u, VectorType const & src_u) {
        div_op_c.apply(bp_c, src_u);
        apply_Mpc_inv(mp_bp_c, bp_c);
        grad_op_c.apply(gu_c, mp_bp_c);
        dst_u = src_u;
        dst_u.add(gamma_ker * bt_sgn, gu_c);
      };

      // 150 CG steps to obtain a discrete coarse near-kernel vector w_{2h} in V_{2h}^1
      VectorType cg_r(u_c1), cg_p(u_c1), cg_Ap;
      mf_c.initialize_dof_vector(cg_Ap, 0);
      VectorType u_ker(u_c1);
      apply_A_ker(cg_Ap, u_ker);
      cg_r.add(-1.0, cg_Ap);
      cg_p        = cg_r;
      double rs_o = cg_r * cg_r;
      for(unsigned int it = 0; it < 150 and rs_o > 1e-28; ++it)
      {
        apply_A_ker(cg_Ap, cg_p);
        double const denom = cg_p * cg_Ap;
        if(std::abs(denom) < 1e-30)
          break;
        double const alpha = rs_o / denom;
        u_ker.add(alpha, cg_p);
        cg_r.add(-alpha, cg_Ap);
        double const rs_n = cg_r * cg_r;
        if(rs_n < 1e-26)
          break;
        cg_p.sadd(rs_n / rs_o, 1.0, cg_r);
        rs_o = rs_n;
      }
      u_c1 = u_ker;

      // Recompute coarse norms on the projected coarse near-kernel mode u_c1
      div_op_c.apply(bp_c, u_c1);
      apply_Mpc_inv(mp_bp_c, bp_c);
      double const b_mpc_n = std::sqrt(std::max(0.0, double(bp_c * mp_bp_c)));

      VectorType u_c1_gh;
      mf_c.initialize_dof_vector(u_c1_gh, 0);
      u_c1_gh.copy_locally_owned_data_from(u_c1);
      u_c1_gh.update_ghost_values();
      u_c_sq   = 0.0;
      div_c_sq = 0.0;
      std::vector<dealii::Tensor<1, dim>> val_c_q(quad_c.size());
      std::vector<dealii::Tensor<2, dim>> grad_c_q(quad_c.size());
      for(auto const & cell : dof_c1.active_cell_iterators())
      {
        if(not cell->is_locally_owned())
          continue;
        fe_val_c.reinit(cell);
        fe_val_c[vel_ex].get_function_values(u_c1_gh, val_c_q);
        fe_val_c[vel_ex].get_function_gradients(u_c1_gh, grad_c_q);
        for(unsigned int q = 0; q < quad_c.size(); ++q)
        {
          double const d = dealii::trace(grad_c_q[q]);
          u_c_sq += (val_c_q[q] * val_c_q[q]) * fe_val_c.JxW(q);
          div_c_sq += d * d * fe_val_c.JxW(q);
        }
      }

      // Exact ExaDG phMG prolongation: V_{2h}^{(1)} -> V_h^{(1)} -> V_h^{(k)}
      dealii::MGTwoLevelTransfer<dim, VectorType> transfer_h;
      transfer_h.reinit_geometric_transfer(dof_f1, dof_c1, empty_c, empty_c);
      u_f1 = 0.0;
      transfer_h.prolongate_and_add(u_f1, u_c1);

      if(deg_u > 1)
      {
        dealii::MGTwoLevelTransfer<dim, VectorType> transfer_p;
        transfer_p.reinit_polynomial_transfer(pde_operator.get_dof_handler_u(),
                                              dof_f1,
                                              empty_c,
                                              empty_c);
        u_fk = 0.0;
        transfer_p.prolongate_and_add(u_fk, u_f1);
      }
      else
      {
        u_fk.copy_locally_owned_data_from(u_f1);
      }

      // Measure fine norms on mapped curved cells + exact discrete ||M_p^{-1/2} B_h u_fk||
      VectorType u_fk_gh;
      u_fk_gh.reinit(u_fk);
      u_fk_gh.copy_locally_owned_data_from(u_fk);
      u_fk_gh.update_ghost_values();

      dealii::QGaussSimplex<dim>          quad_f(deg_u + 1);
      dealii::FEValues<dim>               fe_val_f(fine_map,
                                     pde_operator.get_dof_handler_u().get_fe(),
                                     quad_f,
                                     dealii::update_values | dealii::update_gradients |
                                       dealii::update_JxW_values);
      std::vector<dealii::Tensor<1, dim>> val_f(quad_f.size());
      std::vector<dealii::Tensor<2, dim>> grad_f(quad_f.size());
      double                              u_f_sq = 0.0, div_f_sq = 0.0;
      for(auto const & cell : pde_operator.get_dof_handler_u().active_cell_iterators())
      {
        if(not cell->is_locally_owned())
          continue;
        fe_val_f.reinit(cell);
        fe_val_f[vel_ex].get_function_values(u_fk_gh, val_f);
        fe_val_f[vel_ex].get_function_gradients(u_fk_gh, grad_f);
        for(unsigned int q = 0; q < quad_f.size(); ++q)
        {
          double const d = dealii::trace(grad_f[q]);
          u_f_sq += (val_f[q] * val_f[q]) * fe_val_f.JxW(q);
          div_f_sq += d * d * fe_val_f.JxW(q);
        }
      }

      // Discrete homogeneous L2-DG divergence energy ||M_p^{-1/2} B_h u_fk||_2
      VectorType b_ufk, b_zero, u_zero;
      pde_operator.initialize_vector_pressure(b_ufk);
      pde_operator.initialize_vector_pressure(b_zero);
      pde_operator.initialize_vector_velocity(u_zero);
      u_zero = 0.0;
      pde_operator.evaluate_velocity_divergence_term(b_ufk, u_fk, 0.0);
      pde_operator.evaluate_velocity_divergence_term(b_zero, u_zero, 0.0);
      b_ufk -= b_zero;

      auto const &                                 dof_p = pde_operator.get_dof_handler_p();
      auto const &                                 fe_p  = dof_p.get_fe();
      unsigned int const                           np_c  = fe_p.n_dofs_per_cell();
      dealii::FEValues<dim>                        fe_val_p(fine_map,
                                     fe_p,
                                     quad_f,
                                     dealii::update_values | dealii::update_JxW_values);
      dealii::FullMatrix<double>                   Mp_loc(np_c, np_c), Mp_inv(np_c, np_c);
      dealii::Vector<double>                       bp_loc(np_c), mp_bp(np_c);
      std::vector<dealii::types::global_dof_index> pdofs(np_c);
      double                                       disc_div_energy_sq = 0.0;
      for(auto const & cell_p : dof_p.active_cell_iterators())
      {
        if(not cell_p->is_locally_owned())
          continue;
        fe_val_p.reinit(cell_p);
        Mp_loc = 0.0;
        for(unsigned int q = 0; q < quad_f.size(); ++q)
          for(unsigned int i = 0; i < np_c; ++i)
            for(unsigned int j = 0; j < np_c; ++j)
              Mp_loc(i, j) +=
                fe_val_p.shape_value(i, q) * fe_val_p.shape_value(j, q) * fe_val_p.JxW(q);
        Mp_inv = Mp_loc;
        Mp_inv.gauss_jordan();
        cell_p->get_dof_indices(pdofs);
        for(unsigned int i = 0; i < np_c; ++i)
          bp_loc[i] = b_ufk[pdofs[i]];
        Mp_inv.vmult(mp_bp, bp_loc);
        disc_div_energy_sq += bp_loc * mp_bp;
      }

      double const u_c_n   = std::sqrt(dealii::Utilities::MPI::sum(u_c_sq, this->mpi_comm));
      double const div_c_n = std::sqrt(dealii::Utilities::MPI::sum(div_c_sq, this->mpi_comm));
      double const u_f_n   = std::sqrt(dealii::Utilities::MPI::sum(u_f_sq, this->mpi_comm));
      double const div_f_n = std::sqrt(dealii::Utilities::MPI::sum(div_f_sq, this->mpi_comm));
      double const b_mp_n =
        std::sqrt(dealii::Utilities::MPI::sum(disc_div_energy_sq, this->mpi_comm));

      pcout << std::endl
            << "Prolongation divergence check on coarse near-kernel mode (V_2h^1 -> V_h^" << deg_u
            << "):" << std::endl
            << "  Coarse ||M_p,2h^{-1/2} B_2h w_2h|| / ||w_2h||: " << std::scientific
            << std::setprecision(4) << (b_mpc_n / std::max(u_c_n, 1e-30)) << std::endl
            << "  Fine   ||M_p,h^{-1/2} B_h(I w_2h)|| / ||I w||: "
            << (b_mp_n / std::max(u_f_n, 1e-30)) << std::endl
            << "  Coarse ||div_h w_2h|| / ||w_2h||:              "
            << (div_c_n / std::max(u_c_n, 1e-30)) << std::endl
            << "  Fine   ||div_h(I w_2h)|| / ||I w_2h||:         "
            << (div_f_n / std::max(u_f_n, 1e-30)) << std::endl;

      auto const * coupled_op = dynamic_cast<OperatorCoupled<dim, Number> const *>(&pde_operator);
      VectorType   u_fk_corr;
      pde_operator.initialize_vector_velocity(u_fk_corr);
      if(coupled_op != nullptr and coupled_op->prolongate_velocity_from_2h_to_fine(u_fk_corr, u_c1))
      {
        VectorType u_corr_gh;
        u_corr_gh.reinit(u_fk_corr);
        u_corr_gh.copy_locally_owned_data_from(u_fk_corr);
        u_corr_gh.update_ghost_values();

        double u_fc_sq = 0.0, div_fc_sq = 0.0;
        for(auto const & cell : pde_operator.get_dof_handler_u().active_cell_iterators())
        {
          if(not cell->is_locally_owned())
            continue;
          fe_val_f.reinit(cell);
          fe_val_f[vel_ex].get_function_values(u_corr_gh, val_f);
          fe_val_f[vel_ex].get_function_gradients(u_corr_gh, grad_f);
          for(unsigned int q = 0; q < quad_f.size(); ++q)
          {
            double const d = dealii::trace(grad_f[q]);
            u_fc_sq += (val_f[q] * val_f[q]) * fe_val_f.JxW(q);
            div_fc_sq += d * d * fe_val_f.JxW(q);
          }
        }

        pde_operator.evaluate_velocity_divergence_term(b_ufk, u_fk_corr, 0.0);
        b_ufk -= b_zero;

        double disc_div_corr_sq = 0.0;
        for(auto const & cell_p : dof_p.active_cell_iterators())
        {
          if(not cell_p->is_locally_owned())
            continue;
          fe_val_p.reinit(cell_p);
          Mp_loc = 0.0;
          for(unsigned int q = 0; q < quad_f.size(); ++q)
            for(unsigned int i = 0; i < np_c; ++i)
              for(unsigned int j = 0; j < np_c; ++j)
                Mp_loc(i, j) +=
                  fe_val_p.shape_value(i, q) * fe_val_p.shape_value(j, q) * fe_val_p.JxW(q);
          Mp_inv = Mp_loc;
          Mp_inv.gauss_jordan();
          cell_p->get_dof_indices(pdofs);
          for(unsigned int i = 0; i < np_c; ++i)
            bp_loc[i] = b_ufk[pdofs[i]];
          Mp_inv.vmult(mp_bp, bp_loc);
          disc_div_corr_sq += bp_loc * mp_bp;
        }

        double const u_fc_n   = std::sqrt(dealii::Utilities::MPI::sum(u_fc_sq, this->mpi_comm));
        double const div_fc_n = std::sqrt(dealii::Utilities::MPI::sum(div_fc_sq, this->mpi_comm));
        double const b_mpc_f =
          std::sqrt(dealii::Utilities::MPI::sum(disc_div_corr_sq, this->mpi_comm));

        pcout << "  Corr   ||M_p,h^{-1/2} B_h(I~ w_2h)|| / ||I~ w||: "
              << (b_mpc_f / std::max(u_fc_n, 1e-30)) << std::endl
              << "  Corr   ||div_h(I~ w_2h)|| / ||I~ w_2h||:       "
              << (div_fc_n / std::max(u_fc_n, 1e-30)) << std::endl;
      }
    }
  }

  double const                                   nu_inf;
  double const                                   nu_margin;
  double const                                   kappa;
  double const                                   lambda;
  double const                                   a_param;
  double const                                   n_param;
  bool const                                     use_gnn;
  double const                                   end_time;
  bool const                                     steady;
  bool const                                     measure_prolong;
  bool                                           prolong_measured = false;
  Grid<dim> const *                              grid_ptr         = nullptr;
  std::shared_ptr<BoundaryDescriptor<dim> const> bd_ptr;
  ContractionManifold<dim>                       tube_manifold;
  double const                                   half_length;
  unsigned int const                             mapping_degree_coarse;
  std::string const                              save_solution_file;
  std::string const                              load_reference_file;
  std::string const                              load_frozen_state_file;
  bool                                           frozen_bench_done = false;
  dealii::ConditionalOStream                     pcout;
  Operator const *                               op_ptr = nullptr;
};

template<int dim, typename Number>
class Application : public ApplicationBase<dim, Number>
{
public:
  Application(std::string input_file, MPI_Comm const & comm)
    : ApplicationBase<dim, Number>(input_file, comm)
  {
    patch_data_projection.solver = VertexPatchSolver::Woodbury;
  }

  void
  add_parameters(dealii::ParameterHandler & prm) final
  {
    ApplicationBase<dim, Number>::add_parameters(prm);

    // clang-format off
    prm.enter_subsection("Application");
      prm.add_parameter("ProblemType", problem_type, "Steady or Unsteady.");
      prm.add_parameter("EquationType", equation_type, "Stokes or NavierStokes.");
      prm.add_parameter("TemporalDiscretization", temporal_discretization, "BDFCoupledSolution or BDFConsistentSplitting.");
      prm.add_parameter("TreatmentOfConvectiveTerm", treatment_of_convective_term, "Explicit, LinearlyImplicit, or Implicit.");
      prm.add_parameter("TreatmentOfVariableViscosity", treatment_of_variable_viscosity, "Explicit or Implicit.");
      prm.add_parameter("OrderTimeIntegrator", order_time_integrator, "BDF order (1 or 2).", dealii::Patterns::Integer(1, 3), false);
      prm.add_parameter("TimeStepSize", time_step_size, "Fixed time step size.", dealii::Patterns::Double(0.0, 1e6), false);
      prm.add_parameter("EndTime", end_time, "End time for unsteady run.", dealii::Patterns::Double(0.0, 1e6), false);
      prm.add_parameter("RampTime", ramp_time, "Smooth cosine inflow ramp duration (0 = none).", dealii::Patterns::Double(0.0, 1e6), false);
      prm.add_parameter("PulseAmplitude", pulse_amplitude, "Sinusoidal pulsatile inflow amplitude.", dealii::Patterns::Double(0.0, 10.0), false);
      prm.add_parameter("PulsePeriod", pulse_period, "Pulsatile inflow period.", dealii::Patterns::Double(1e-6, 1e6), false);

      // Geometry: smooth 4:1 axisymmetric curved contraction die or 3D curved pipe
      prm.add_parameter("GeometryType", geometry_type, "Contraction or CurvedPipe.");
      prm.add_parameter("PipeBendAmplitude", pipe_bend_amplitude, "Centerline bend amplitude for CurvedPipe.", dealii::Patterns::Double(0.0, 1e3), false);
      prm.add_parameter("MeasureProlongationDivergence", measure_prolongation_div, "Measure discrete divergence introduced by phMG prolongation.", dealii::Patterns::Bool(), false);
      prm.add_parameter("RadiusIn", radius_in, "Upstream reservoir / pipe radius.", dealii::Patterns::Double(1e-6, 1e6), false);
      prm.add_parameter("RadiusOut", radius_out, "Downstream capillary die radius.", dealii::Patterns::Double(1e-6, 1e6), false);
      prm.add_parameter("HalfLength", half_length, "Half length of die along x in [-L, L].", dealii::Patterns::Double(1e-6, 1e6), false);
      prm.add_parameter("TransitionWidth", transition_width, "Smooth tanh contraction width.", dealii::Patterns::Double(1e-6, 1e6), false);
      prm.add_parameter("AxialSubdivisions", axial_subdivisions, "Coarse axial hex slices.", dealii::Patterns::Integer(1, 64), false);
      prm.add_parameter("PreRefineHex", pre_refine_hex, "Hex refinements on cylindrical manifold before tet split.", dealii::Patterns::Integer(0, 3), false);
      prm.add_parameter("SimplexDivisions", simplex_divisions, "Tets per hex (6 or 24).", dealii::Patterns::Integer(6, 24), false);
      prm.add_parameter("MappingDegree", mapping_degree, "Mapping polynomial degree.", dealii::Patterns::Integer(1, 5), false);
      prm.add_parameter("MappingDegreeCoarseGrids", mapping_degree_coarse_grids, "Coarse grid mapping degree.", dealii::Patterns::Integer(1, 5), false);

      // Flow & Carreau-Yasuda polymer-melt rheology
      prm.add_parameter("InletMaxVelocity", inlet_max_velocity, "Peak centerline inflow velocity.", dealii::Patterns::Double(0.0, 1e6), false);
      prm.add_parameter("KinematicViscosity", kinematic_viscosity, "Infinite-shear viscosity nu_inf.", dealii::Patterns::Double(1e-12, 1e12), false);
      prm.add_parameter("UseGeneralizedNewtonianModel", use_gnn, "Enable Carreau-Yasuda shear-thinning.", dealii::Patterns::Bool(), false);
      prm.add_parameter("ViscosityContrast", viscosity_contrast, "Nominal contrast nu_0 / nu_inf.", dealii::Patterns::Double(1.0, 1e9), false);
      prm.add_parameter("CarreauKappa", carreau_kappa, "Carreau-Yasuda kappa.", dealii::Patterns::Double(0.0, 1e6), false);
      prm.add_parameter("CarreauLambda", carreau_lambda, "Carreau-Yasuda relaxation time lambda.", dealii::Patterns::Double(0.0, 1e9), false);
      prm.add_parameter("CarreauA", carreau_a, "Carreau-Yasuda transition exponent a.", dealii::Patterns::Double(1e-3, 100.0), false);
      prm.add_parameter("CarreauN", carreau_n, "Carreau-Yasuda power-law index n.", dealii::Patterns::Double(0.05, 1.0), false);

      // Solver & AL preconditioner
      prm.add_parameter("AbsTol", abs_tol, "Linear solver absolute tolerance.", dealii::Patterns::Double(0.0, 1e12), false);
      prm.add_parameter("RelTol", rel_tol, "Linear solver relative tolerance.", dealii::Patterns::Double(0.0, 1.0), false);
      prm.add_parameter("AbsTolNewton", abs_tol_newton, "Newton / steady absolute tolerance.", dealii::Patterns::Double(0.0, 1e12), false);
      prm.add_parameter("RelTolNewton", rel_tol_newton, "Newton / steady relative tolerance.", dealii::Patterns::Double(0.0, 1.0), false);
      prm.add_parameter("UseDivergencePenalty", use_div_penalty, "Enable DG divergence penalty.", dealii::Patterns::Bool(), false);
      prm.add_parameter("DivergencePenaltyFactor", div_penalty_factor, "DG divergence penalty factor.", dealii::Patterns::Double(0.0, 1e6), false);
      prm.add_parameter("UseContinuityPenalty", use_conti_penalty, "Enable DG normal-continuity penalty.", dealii::Patterns::Bool(), false);
      prm.add_parameter("ContinuityPenaltyFactor", conti_penalty_factor, "DG continuity penalty factor.", dealii::Patterns::Double(0.0, 1e6), false);
      prm.add_parameter("PreconditionerProjection", preconditioner_projection, "Preconditioner for splitting penalty/projection step.");
      prm.add_parameter("SpatialDiscretization", spatial_discretization, "Velocity space: L2 (DG) or HDIV (BDM), HDIV without continuity penalty.");
      prm.add_parameter("PatchSolverProjection", patch_data_projection.solver, "Vertex patch solver of the HDIV projection multigrid.");
      prm.add_parameter("PatchCombinationProjection", patch_data_projection.combination, "Vertex patch combination of the HDIV projection multigrid.");
      prm.add_parameter("SmootherProjection", smoother_projection, "Smoother of the HDIV projection multigrid.");
      prm.add_parameter("SmootherPreconditionerProjection", smoother_preconditioner_projection, "Smoother preconditioner of the HDIV projection multigrid.");
      prm.add_parameter("SmootherIterationsProjection", smoother_iterations_projection, "Smoother iterations of the HDIV projection multigrid.", dealii::Patterns::Integer(1, 50), false);
      prm.add_parameter("PreconditionerMass", preconditioner_mass, "Preconditioner of the global mass solves (HDIV).");
      prm.add_parameter("SmootherPreconditionerMomentum", smoother_preconditioner_momentum, "Preconditioner of the Chebyshev smoother of the splitting momentum multigrid.");
      prm.add_parameter("MultigridTypeProjection", multigrid_type_projection, "Multigrid type of the HDIV projection multigrid (pMG, phMG).");
      prm.add_parameter("RotationalFormulation", rotational_formulation, "Rotational pressure-correction form.", dealii::Patterns::Bool(), false);
      prm.add_parameter("PressureDirichletBCWithViscousStress", pressure_dirichlet_bc_with_viscous_stress, "DS/CS: normal viscous stress in the pressure Dirichlet data.", dealii::Patterns::Bool(), false);
      prm.add_parameter("OrderPressureExtrapolation", order_pressure_extrapolation, "Pressure extrapolation order in pressure-correction (0, 1, or 2).", dealii::Patterns::Integer(0, 2), false);
      prm.add_parameter("MaxIterLinear", max_iter_linear, "Max linear solver iterations.", dealii::Patterns::Integer(1, 10000), false);
      prm.add_parameter("MaxIterNewton", max_iter_newton, "Max Newton iterations.", dealii::Patterns::Integer(0, 500), false);
      prm.add_parameter("GradDivCoefficient", grad_div_coefficient, "Grad-div / AL coefficient gamma.", dealii::Patterns::Double(0.0, 1e12), false);
      prm.add_parameter("GradDivFormulation", grad_div_formulation, "Grad-div formulation.");
      prm.add_parameter("GradDivWeighting", grad_div_weighting, "Grad-div weighting (Constant or Viscosity).");
      prm.add_parameter("GradDivTransferCorrection", grad_div_transfer_correction, "Optional divergence correction of phMG intergrid transfers.");
      prm.add_parameter("GradDivTransferCorrectionIterations", grad_div_transfer_correction_iterations, "Smoother iterations used in GradDivTransferCorrection.", dealii::Patterns::Integer(0, 20), false);
      prm.add_parameter("PenaltyTermsInVelocityPreconditioner", penalty_terms_in_velocity_preconditioner, "Include div/conti penalties in velocity MG.", dealii::Patterns::Bool(), false);
      prm.add_parameter("PreconditionerPressureBlock", preconditioner_pressure_block, "Pressure Schur preconditioner.");
      prm.add_parameter("PCDReverseOrdering", pcd_reverse_ordering, "Use reverse (-L_p)^{-1} C_p M_p^{-1} ordering in variable-viscosity PCD.", dealii::Patterns::Bool(), false);
      prm.add_parameter("IterativeSolveOfPressureBlock", iterative_solve_of_pressure_block, "Solve -L_p iteratively inside Schur preconditioner.", dealii::Patterns::Bool(), false);
      prm.add_parameter("MultigridTypePressureBlock", multigrid_type_pressure_block, "Pressure-block MG type (cphMG, phMG, etc.).");
      prm.add_parameter("MultigridCoarseSolverPressureBlock", multigrid_coarse_solver_pressure_block, "Pressure-block MG coarse solver.");
      prm.add_parameter("MultigridCoarseDirectSolverPressureBlock", multigrid_coarse_direct_solver_pressure_block, "Direct coarse backend for pressure MG.");
      prm.add_parameter("MultigridTypeVelocityBlock", multigrid_type_velocity_block, "Velocity MG type (pMG, phMG, etc.).");
      prm.add_parameter("MultigridCoarseSolverVelocityBlock", multigrid_coarse_solver_velocity_block, "Velocity MG coarse solver.");
      prm.add_parameter("MultigridCoarseDirectSolverVelocityBlock", multigrid_coarse_direct_solver_velocity_block, "Direct coarse backend (AmesosKLU, PETScMUMPS, PETScMUMPSBLR).");
      prm.add_parameter("SmootherVelocityBlock", smoother_velocity_block, "Velocity MG smoother.");
      prm.add_parameter("SmootherPreconditionerVelocityBlock", smoother_preconditioner_velocity_block, "Velocity MG smoother preconditioner.");
      prm.add_parameter("SmootherIterationsVelocityBlock", smoother_iterations_velocity_block, "Velocity MG smoother iterations.", dealii::Patterns::Integer(1, 50), false);
      prm.add_parameter("PatchSolver", patch_data.solver, "Vertex patch solver.");
      prm.add_parameter("PatchCombination", patch_data.combination, "Vertex patch combination.");
      prm.add_parameter("PatchWoodburyInnerIterations", patch_data.woodbury_inner_iterations, "Inner GMRES iterations for Woodbury.", dealii::Patterns::Integer(0, 50), false);
      prm.add_parameter("WoodburyCacheUnweightedTraces", patch_data.woodbury_cache_unweighted_traces, "Cache unweighted trace bases across viscosity updates.", dealii::Patterns::Bool(), false);
      prm.add_parameter("PatchPrintTimings", patch_data.print_timings, "Print Woodbury/Schwarz timing breakdown.", dealii::Patterns::Bool(), false);
      prm.add_parameter("PrintNewtonIterations", print_newton_iterations, "Print per-iteration Newton diagnostics.", dealii::Patterns::Bool(), false);
      prm.add_parameter("UpdatePreconditionerEveryNewtonIterations", update_prec_newton, "Update coupled preconditioner every N Newton iters (0 = disable periodic).", dealii::Patterns::Integer(0, 1000), false);
      prm.add_parameter("UpdatePreconditionerKrylovGrowthFactor", update_prec_krylov_factor, "Rebuild coupled preconditioner if Krylov iters grow by this factor (>0).", dealii::Patterns::Double(0.0, 100.0), false);
      prm.add_parameter("UpdatePreconditionerEveryTimeSteps", update_prec_ts, "Update coupled preconditioner every N time steps.", dealii::Patterns::Integer(1), false);
      prm.add_parameter("UpdatePreconditionerIterationGrowthFactor", update_prec_iteration_growth_factor, "Rebuild the coupled, momentum, and projection preconditioners if the iterations exceed this factor times the iterations after the last rebuild (0: off).", dealii::Patterns::Double(0.0), false);
      prm.add_parameter("UpdatePreconditionerCostFactor", update_prec_cost_factor, "Rebuild the coupled, momentum, and projection preconditioners if the accumulated time of the excess iterations exceeds this factor times the rebuild time (0: off).", dealii::Patterns::Double(0.0), false);
      prm.add_parameter("PrintPreconditionerUpdates", print_preconditioner_updates, "Print every preconditioner rebuild and its trigger.", dealii::Patterns::Bool(), false);
      prm.add_parameter("UpdatePreconditionerProjectionEveryTimeSteps", update_prec_ts_projection, "Update the projection preconditioner every N time steps (0: as UpdatePreconditionerEveryTimeSteps).", dealii::Patterns::Integer(0, 1000), false);
      prm.add_parameter("SaveSolutionFile", save_solution_file, "Optional binary prefix to save rank-local (u,p) DoF vectors.");
      prm.add_parameter("LoadReferenceSolutionFile", load_reference_file, "Optional binary prefix to compute exact L2 field error vs reference.");
      prm.add_parameter("LoadFrozenStateFile", load_frozen_state_file, "Optional binary prefix to solve one frozen Newton linearization.");
    prm.leave_subsection();
    // clang-format on
  }

private:
  void
  set_parameters() final
  {
    // MATHEMATICAL MODEL
    this->param.problem_type                   = problem_type;
    this->param.equation_type                  = equation_type;
    this->param.formulation_viscous_term       = FormulationViscousTerm::DivergenceFormulation;
    this->param.formulation_convective_term    = FormulationConvectiveTerm::ConvectiveFormulation;
    this->param.use_outflow_bc_convective_term = true;
    this->param.right_hand_side                = false;

    // PHYSICAL QUANTITIES
    this->param.start_time = 0.0;
    this->param.end_time   = end_time;
    this->param.viscosity  = kinematic_viscosity;
    this->param.density    = 1.0;

    // GENERALIZED NEWTONIAN CARREAU-YASUDA
    this->param.generalized_newtonian_model_data.is_active = use_gnn;
    this->param.generalized_newtonian_model_data.generalized_newtonian_model =
      GeneralizedNewtonianViscosityModel::GeneralizedCarreauYasuda;
    this->param.generalized_newtonian_model_data.viscosity_margin =
      (viscosity_contrast - 1.0) * kinematic_viscosity;
    this->param.generalized_newtonian_model_data.kappa  = carreau_kappa;
    this->param.generalized_newtonian_model_data.lambda = carreau_lambda;
    this->param.generalized_newtonian_model_data.a      = carreau_a;
    this->param.generalized_newtonian_model_data.n      = carreau_n;

    this->param.treatment_of_variable_viscosity = treatment_of_variable_viscosity;

    // TEMPORAL DISCRETIZATION (supports direct Steady Coupled AND pseudo-time Steady Splitting!)
    this->param.solver_type =
      (problem_type == ProblemType::Steady and
       temporal_discretization == TemporalDiscretization::BDFCoupledSolution) ?
        SolverType::Steady :
        SolverType::Unsteady;
    if(problem_type == ProblemType::Steady and this->param.solver_type == SolverType::Unsteady)
    {
      this->param.convergence_criterion_steady_problem =
        (temporal_discretization == TemporalDiscretization::BDFPressureCorrection) ?
          ConvergenceCriterionSteadyProblem::ResidualSteadyNavierStokes :
          ConvergenceCriterionSteadyProblem::SolutionIncrement;
      this->param.abs_tol_steady           = abs_tol_newton;
      this->param.rel_tol_steady           = rel_tol_newton;
      this->param.end_time                 = std::max(end_time, 1.0e6);
      this->param.max_number_of_time_steps = 5000;
    }
    this->param.temporal_discretization              = temporal_discretization;
    this->param.treatment_of_convective_term         = treatment_of_convective_term;
    this->param.order_time_integrator                = order_time_integrator;
    this->param.start_with_low_order                 = true;
    this->param.calculation_of_time_step_size        = TimeStepCalculation::UserSpecified;
    this->param.adaptive_time_stepping               = false;
    this->param.time_step_size                       = time_step_size;
    this->param.solver_info_data.interval_time_steps = 1;
    this->param.rotational_formulation               = rotational_formulation;
    this->param.pressure_dirichlet_bc_with_viscous_stress =
      pressure_dirichlet_bc_with_viscous_stress;
    this->param.order_pressure_extrapolation = order_pressure_extrapolation;

    // SPATIAL DISCRETIZATION
    this->param.grid.element_type                 = ElementType::Simplex;
    this->param.grid.triangulation_type           = TriangulationType::FullyDistributed;
    this->param.grid.create_coarse_triangulations = true;
    this->param.mapping_degree                    = mapping_degree;
    this->param.mapping_degree_coarse_grids       = mapping_degree_coarse_grids;
    this->param.degree_p                          = DegreePressure::MixedOrder;
    this->param.spatial_discretization            = spatial_discretization;
    bool const hdiv = (spatial_discretization == SpatialDiscretization::HDIV);
    // HDIV: the point-Jacobi preconditioned mass solve on the curved
    // tetrahedra needs about 1200 iterations for the default tolerance
    if(hdiv)
      this->param.inverse_mass_operator.solver_data.max_iter = 5000;
    this->param.inverse_mass_operator.preconditioner = preconditioner_mass;

    // Penalty terms
    this->param.use_divergence_penalty               = use_div_penalty;
    this->param.divergence_penalty_factor            = div_penalty_factor;
    this->param.use_continuity_penalty               = use_conti_penalty and not(hdiv);
    this->param.continuity_penalty_factor            = conti_penalty_factor;
    this->param.continuity_penalty_components        = ContinuityPenaltyComponents::Normal;
    this->param.continuity_penalty_use_boundary_data = true;
    this->param.apply_penalty_terms_in_postprocessing_step =
      (this->param.problem_type == ProblemType::Unsteady and
       this->param.temporal_discretization != TemporalDiscretization::BDFCoupledSolution);
    this->param.include_penalty_terms_in_velocity_preconditioner =
      penalty_terms_in_velocity_preconditioner;

    // Viscous IP
    this->param.IP_formulation_viscous = InteriorPenaltyFormulation::SIPG;

    // Numerical parameters for curved simplices
    this->param.use_cell_based_face_loops                           = false;
    this->param.implement_block_diagonal_preconditioner_matrix_free = false;
    this->param.quad_rule_linearization                   = QuadratureRuleLinearization::Standard;
    this->param.inverse_mass_operator.implementation_type = InverseMassType::BlockMatrices;
    this->param.inverse_mass_preconditioner.implementation_type = InverseMassType::BlockMatrices;

    // CONSISTENT SPLITTING / PROJECTION SETTINGS (when selected)
    this->param.initial_guess_type_pressure_poisson = InitialGuessType::Extrapolation;
    this->param.initial_guess_type_momentum         = InitialGuessType::Extrapolation;
    this->param.solver_data_pressure_poisson =
      SolverData(max_iter_linear, abs_tol, rel_tol, LinearSolver::CG, 30);
    this->param.preconditioner_pressure_poisson      = PreconditionerPressurePoisson::Multigrid;
    this->param.multigrid_data_pressure_poisson.type = MultigridType::cphMG;
    this->param.multigrid_data_pressure_poisson.p_sequence = PSequenceType::DecreaseByOne;
    this->param.multigrid_data_pressure_poisson.smoother_data.iterations = 5;
    this->param.multigrid_data_pressure_poisson.smoother_data.smoother =
      MultigridSmoother::Chebyshev;
    this->param.multigrid_data_pressure_poisson.smoother_data.preconditioner =
      PreconditionerSmoother::PointJacobi;
    this->param.multigrid_data_pressure_poisson.coarse_problem.solver =
      MultigridCoarseGridSolver::CG;
    this->param.multigrid_data_pressure_poisson.coarse_problem.preconditioner =
      MultigridCoarseGridPreconditioner::AMG;
    this->param.update_preconditioner_pressure_poisson = false;

    this->param.solver_data_projection =
      SolverData(max_iter_linear, abs_tol, rel_tol, LinearSolver::CG);
    this->param.preconditioner_projection                = preconditioner_projection;
    this->param.preconditioner_block_diagonal_projection = Elementwise::Preconditioner::PointJacobi;
    this->param.multigrid_data_projection.type           = MultigridType::cphMG;
    this->param.multigrid_data_projection.p_sequence     = PSequenceType::DecreaseByOne;
    this->param.multigrid_data_projection.smoother_data.iterations = 5;
    this->param.multigrid_data_projection.smoother_data.smoother   = MultigridSmoother::Chebyshev;
    this->param.multigrid_data_projection.smoother_data.preconditioner =
      PreconditionerSmoother::PointJacobi;
    this->param.multigrid_data_projection.coarse_problem.solver = MultigridCoarseGridSolver::CG;
    this->param.multigrid_data_projection.coarse_problem.preconditioner =
      MultigridCoarseGridPreconditioner::AMG;
    if(hdiv)
    {
      // vertex patches contain the discrete divergence-free functions, which
      // the penalty term does not damp, see Arnold, Falk, Winther (2000)
      MultigridData & mg_data                 = this->param.multigrid_data_projection;
      mg_data.type                            = multigrid_type_projection;
      mg_data.smoother_data.smoother          = smoother_projection;
      mg_data.smoother_data.preconditioner    = smoother_preconditioner_projection;
      mg_data.smoother_data.iterations        = smoother_iterations_projection;
      mg_data.smoother_data.relaxation_factor = 1.0;
      mg_data.smoother_data.vertex_patch      = patch_data_projection;
      mg_data.coarse_problem.solver           = MultigridCoarseGridSolver::Direct;
      mg_data.coarse_problem.direct_solver    = multigrid_coarse_direct_solver_velocity_block;
    }
    this->param.update_preconditioner_projection =
      (preconditioner_projection == PreconditionerProjection::Multigrid or
       preconditioner_projection == PreconditionerProjection::PointJacobi or
       preconditioner_projection == PreconditionerProjection::BlockJacobi);
    this->param.update_preconditioner_projection_every_time_steps =
      update_prec_ts_projection > 0 ? update_prec_ts_projection : update_prec_ts;

    this->param.newton_solver_data_momentum =
      Newton::SolverData(max_iter_newton, abs_tol_newton, rel_tol_newton);
    this->param.solver_data_momentum =
      SolverData(max_iter_linear,
                 abs_tol,
                 rel_tol,
                 this->param.non_explicit_convective_problem() ? LinearSolver::FGMRES :
                                                                 LinearSolver::CG,
                 100);
    this->param.update_preconditioner_momentum                   = true;
    this->param.update_preconditioner_momentum_every_newton_iter = update_prec_newton;
    this->param.update_preconditioner_momentum_every_time_steps  = update_prec_ts;
    this->param.preconditioner_momentum            = MomentumPreconditioner::Multigrid;
    this->param.multigrid_operator_type_momentum   = MultigridOperatorType::ReactionDiffusion;
    this->param.multigrid_data_momentum.type       = MultigridType::cphMG;
    this->param.multigrid_data_momentum.p_sequence = PSequenceType::DecreaseByOne;
    this->param.multigrid_data_momentum.smoother_data.iterations = 5;
    this->param.multigrid_data_momentum.smoother_data.smoother   = MultigridSmoother::Chebyshev;
    this->param.multigrid_data_momentum.smoother_data.preconditioner =
      smoother_preconditioner_momentum;
    this->param.multigrid_data_momentum.coarse_problem.solver =
      this->param.non_explicit_convective_problem() ? MultigridCoarseGridSolver::GMRES :
                                                      MultigridCoarseGridSolver::CG;
    this->param.multigrid_data_momentum.coarse_problem.preconditioner =
      MultigridCoarseGridPreconditioner::AMG;
    if(hdiv)
    {
      this->param.multigrid_data_momentum.type                  = MultigridType::phMG;
      this->param.multigrid_data_momentum.coarse_problem.solver = MultigridCoarseGridSolver::Direct;
      this->param.multigrid_data_momentum.coarse_problem.direct_solver =
        multigrid_coarse_direct_solver_velocity_block;
    }

    // COUPLED SOLVER SETTINGS
    this->param.newton_solver_data_coupled =
      Newton::SolverData(max_iter_newton, abs_tol_newton, rel_tol_newton);
    this->param.newton_solver_data_coupled.print_iterations = print_newton_iterations;
    this->param.solver_data_coupled                         = SolverData(
      max_iter_linear, abs_tol, rel_tol, LinearSolver::FGMRES, std::min(max_iter_linear, 200u));

    this->param.preconditioner_coupled        = PreconditionerCoupled::BlockTriangular;
    this->param.update_preconditioner_coupled = true;
    this->param.update_preconditioner_coupled_every_newton_iter    = update_prec_newton;
    this->param.update_preconditioner_coupled_krylov_growth_factor = update_prec_krylov_factor;
    this->param.update_preconditioner_coupled_every_time_steps     = update_prec_ts;

    this->param.preconditioner_velocity_block = MomentumPreconditioner::Multigrid;
    this->param.multigrid_operator_type_velocity_block =
      (equation_type == EquationType::Stokes) ? MultigridOperatorType::ReactionDiffusion :
                                                MultigridOperatorType::ReactionConvectionDiffusion;
    this->param.multigrid_data_velocity_block.type       = multigrid_type_velocity_block;
    this->param.multigrid_data_velocity_block.p_sequence = PSequenceType::DecreaseByOne;
    this->param.multigrid_data_velocity_block.smoother_data.smoother = smoother_velocity_block;
    this->param.multigrid_data_velocity_block.smoother_data.preconditioner =
      smoother_preconditioner_velocity_block;
    this->param.multigrid_data_velocity_block.smoother_data.iterations =
      smoother_iterations_velocity_block;
    this->param.multigrid_data_velocity_block.smoother_data.relaxation_factor = 0.7;
    this->param.multigrid_data_velocity_block.smoother_data.vertex_patch      = patch_data;
    this->param.multigrid_data_velocity_block.coarse_problem.solver =
      multigrid_coarse_solver_velocity_block;
    this->param.multigrid_data_velocity_block.coarse_problem.direct_solver =
      multigrid_coarse_direct_solver_velocity_block;
    this->param.iterative_solve_of_velocity_block = false;

    this->param.preconditioner_pressure_block      = preconditioner_pressure_block;
    this->param.pcd_reverse_ordering               = pcd_reverse_ordering;
    this->param.multigrid_data_pressure_block.type = multigrid_type_pressure_block;
    this->param.multigrid_data_pressure_block.coarse_problem.solver =
      multigrid_coarse_solver_pressure_block;
    this->param.multigrid_data_pressure_block.coarse_problem.direct_solver =
      multigrid_coarse_direct_solver_pressure_block;
    this->param.multigrid_data_pressure_block.coarse_problem.preconditioner =
      MultigridCoarseGridPreconditioner::AMG;
    this->param.iterative_solve_of_pressure_block = iterative_solve_of_pressure_block;
    this->param.solver_data_pressure_block = SolverData(200, 1.e-12, 1.e-6, LinearSolver::CG);

    // rebuilds of the preconditioners triggered by the solves
    PreconditionerUpdateData preconditioner_update;
    preconditioner_update.iteration_growth_factor         = update_prec_iteration_growth_factor;
    preconditioner_update.cost_factor                     = update_prec_cost_factor;
    preconditioner_update.print                           = print_preconditioner_updates;
    this->param.solver_data_coupled.preconditioner_update = preconditioner_update;
    this->param.solver_data_coupled.preconditioner_update.label    = "coupled";
    this->param.solver_data_momentum.preconditioner_update         = preconditioner_update;
    this->param.solver_data_momentum.preconditioner_update.label   = "momentum";
    this->param.solver_data_projection.preconditioner_update       = preconditioner_update;
    this->param.solver_data_projection.preconditioner_update.label = "projection";

    if(temporal_discretization == TemporalDiscretization::BDFCoupledSolution)
    {
      this->param.grad_div_coefficient                    = grad_div_coefficient;
      this->param.grad_div_penalty_factor                 = 1.0;
      this->param.grad_div_formulation                    = grad_div_formulation;
      this->param.grad_div_weighting                      = grad_div_weighting;
      this->param.grad_div_transfer_correction            = grad_div_transfer_correction;
      this->param.grad_div_transfer_correction_iterations = grad_div_transfer_correction_iterations;
    }
    else
    {
      this->param.grad_div_coefficient = 0.0;
    }
  }

  ContractionManifold<dim>
  make_tube_manifold() const
  {
    bool const is_pipe = (geometry_type == "CurvedPipe");
    return ContractionManifold<dim>(radius_in,
                                    radius_out,
                                    0.0 /* x_center */,
                                    transition_width,
                                    is_pipe,
                                    half_length,
                                    pipe_bend_amplitude);
  }

  void
  create_grid(Grid<dim> &                                       grid,
              std::shared_ptr<dealii::Mapping<dim>> &           mapping,
              std::shared_ptr<MultigridMappings<dim, Number>> & multigrid_mappings) final
  {
    this->grid_ptr                                      = &grid;
    ContractionManifold<dim> const contraction_manifold = make_tube_manifold();

    auto const lambda_create_triangulation =
      [&](dealii::Triangulation<dim, dim> &                        tria,
          std::vector<dealii::GridTools::PeriodicFacePair<
            typename dealii::Triangulation<dim>::cell_iterator>> & periodic_face_pairs,
          unsigned int const                                       global_refinements,
          std::vector<unsigned int> const &                        vector_local_refinements) {
        (void)periodic_face_pairs;
        (void)vector_local_refinements;

        if constexpr(dim == 3)
        {
          // Build unit-radius cylinder along x in [-half_length, half_length]
          // Boundary IDs from deal.II subdivided_cylinder: 0 = hull, 1 = x=-L, 2 = x=+L
          dealii::Triangulation<dim> tria_hex;
          dealii::GridGenerator::subdivided_cylinder(tria_hex,
                                                     axial_subdivisions,
                                                     1.0,
                                                     half_length);
          tria_hex.set_manifold(0, dealii::CylindricalManifold<dim>(0 /* x-axis */));
          if(pre_refine_hex > 0)
            tria_hex.refine_global(pre_refine_hex);

          dealii::Triangulation<dim> tria_flat;
          dealii::GridGenerator::flatten_triangulation(tria_hex, tria_flat);
          tria_flat.set_all_manifold_ids(dealii::numbers::flat_manifold_id);

          dealii::GridGenerator::convert_hypercube_to_simplex_mesh(tria_flat,
                                                                   tria,
                                                                   simplex_divisions);

          // Refine the flat reference simplex mesh BEFORE attaching the curved
          // contraction manifold so deal.II picks identical octahedron refinement
          // diagonals in both the serial partitioner and FullyDistributed ranks.
          if(global_refinements > 0)
            tria.refine_global(global_refinements);
        }
        else
        {
          AssertThrow(false, dealii::ExcMessage("polymer_contraction supports dim == 3 only."));
        }
      };

    GridUtilities::create_triangulation_with_multigrid<dim>(grid,
                                                            this->mpi_comm,
                                                            this->param.grid,
                                                            true /* involves_h_multigrid */,
                                                            lambda_create_triangulation,
                                                            {} /* no local refinements */);

    // Map every level (fine + coarse_triangulations) onto the circular curved
    // tube/contraction and attach ContractionManifold (interior ID 0) plus
    // TubeWallManifold (circular hull ID 1 on boundary 0) on all levels.
    TubeWallManifold<dim> const tube_wall_manifold(contraction_manifold);
    auto                        map_and_attach_manifold = [&](dealii::Triangulation<dim> & tria) {
      tria.set_all_manifold_ids(0);
      for(auto const & cell : tria.cell_iterators())
        for(unsigned int const f : cell->face_indices())
          if(cell->face(f)->at_boundary() and cell->face(f)->boundary_id() == 0)
            cell->face(f)->set_all_manifold_ids(1);
      tria.set_manifold(0, contraction_manifold);
      tria.set_manifold(1, tube_wall_manifold);

      std::vector<bool> vertex_touched(tria.n_vertices(), false);
      for(auto const & cell : tria.cell_iterators())
      {
        for(unsigned int const v : cell->vertex_indices())
        {
          unsigned int const vid = cell->vertex_index(v);
          if(not vertex_touched[vid])
          {
            dealii::Point<dim> const p_ref = cell->vertex(v);
            if constexpr(dim == 3)
            {
              if(pre_refine_hex == 0)
              {
                double Y = p_ref[1];
                double Z = p_ref[2];
                map_ogrid_square_to_unit_disk(p_ref[1], p_ref[2], Y, Z);
                cell->vertex(v) = contraction_manifold.push_forward_unit_disk(p_ref[0], Y, Z);
              }
              else
              {
                cell->vertex(v) =
                  contraction_manifold.push_forward_unit_disk(p_ref[0], p_ref[1], p_ref[2]);
              }
            }
            else
            {
              cell->vertex(v) = contraction_manifold.push_forward(p_ref);
            }
            vertex_touched[vid] = true;
          }
        }
      }
    };
    map_and_attach_manifold(*grid.triangulation);
    for(auto const & coarse_tria : grid.coarse_triangulations)
      map_and_attach_manifold(const_cast<dealii::Triangulation<dim> &>(*coarse_tria));

    GridUtilities::create_mapping_with_multigrid(mapping,
                                                 multigrid_mappings,
                                                 this->param.grid.element_type,
                                                 this->param.mapping_degree,
                                                 this->param.mapping_degree_coarse_grids,
                                                 true /* involves_h_multigrid */);
  }

  void
  set_boundary_descriptor() final
  {
    ContractionManifold<dim> const contraction_manifold = make_tube_manifold();
    double const                   r_at_inlet           = contraction_manifold.radius(-half_length);

    typedef typename std::pair<dealii::types::boundary_id, std::shared_ptr<dealii::Function<dim>>>
      pair;

    // 0: no-slip curved contraction / pipe wall
    this->boundary_descriptor->velocity->dirichlet_bc.insert(
      pair(0, new dealii::Functions::ZeroFunction<dim>(dim)));
    this->boundary_descriptor->pressure->neumann_bc.insert(0);

    // 1: parabolic inflow at x = -half_length
    this->boundary_descriptor->velocity->dirichlet_bc.insert(
      pair(1,
           new InflowVelocityBC<dim>(
             inlet_max_velocity, r_at_inlet, ramp_time, pulse_amplitude, pulse_period)));
    this->boundary_descriptor->pressure->neumann_bc.insert(1);

    // 2: open stress-free Neumann outflow at x = +half_length
    this->boundary_descriptor->velocity->neumann_bc.insert(
      pair(2, new dealii::Functions::ZeroFunction<dim>(dim)));
    this->boundary_descriptor->pressure->dirichlet_bc.insert(
      pair(2, new dealii::Functions::ZeroFunction<dim>(1)));
  }

  void
  set_field_functions() final
  {
    this->field_functions->initial_solution_velocity.reset(
      new dealii::Functions::ZeroFunction<dim>(dim));
    this->field_functions->initial_solution_pressure.reset(
      new dealii::Functions::ZeroFunction<dim>(1));
    this->field_functions->analytical_solution_pressure.reset(
      new dealii::Functions::ZeroFunction<dim>(1));
    this->field_functions->right_hand_side.reset(new dealii::Functions::ZeroFunction<dim>(dim));
  }

  std::shared_ptr<PostProcessorBase<dim, Number>>
  create_postprocessor() final
  {
    PostProcessorData<dim> pp_data;
    pp_data.output_data.time_control_data.is_active        = this->output_parameters.write;
    pp_data.output_data.time_control_data.start_time       = 0.0;
    pp_data.output_data.time_control_data.trigger_interval = end_time;
    pp_data.output_data.directory                          = this->output_parameters.directory;
    pp_data.output_data.filename                           = this->output_parameters.filename;
    pp_data.output_data.write_viscosity                    = true;
    pp_data.output_data.write_shear_rate                   = true;
    pp_data.output_data.write_velocity_magnitude           = true;
    pp_data.output_data.degree                             = this->param.degree_u;

    double const nu_margin = (viscosity_contrast - 1.0) * kinematic_viscosity;
    return std::make_shared<PostProcessorPolymer<dim, Number>>(pp_data,
                                                               this->mpi_comm,
                                                               kinematic_viscosity,
                                                               nu_margin,
                                                               carreau_kappa,
                                                               carreau_lambda,
                                                               carreau_a,
                                                               carreau_n,
                                                               use_gnn,
                                                               end_time,
                                                               problem_type == ProblemType::Steady,
                                                               measure_prolongation_div,
                                                               this->grid_ptr,
                                                               this->boundary_descriptor,
                                                               make_tube_manifold(),
                                                               half_length,
                                                               mapping_degree_coarse_grids,
                                                               save_solution_file,
                                                               load_reference_file,
                                                               load_frozen_state_file);
  }

  ProblemType                  problem_type            = ProblemType::Unsteady;
  EquationType                 equation_type           = EquationType::NavierStokes;
  TemporalDiscretization       temporal_discretization = TemporalDiscretization::BDFCoupledSolution;
  TreatmentOfConvectiveTerm    treatment_of_convective_term = TreatmentOfConvectiveTerm::Implicit;
  TreatmentOfVariableViscosity treatment_of_variable_viscosity =
    TreatmentOfVariableViscosity::Implicit;
  unsigned int order_time_integrator = 2;
  double       time_step_size        = 0.1;
  double       end_time              = 1.0;
  double       ramp_time             = 0.5;
  double       pulse_amplitude       = 0.0;
  double       pulse_period          = 1.0;

  std::string  geometry_type               = "Contraction";
  double       pipe_bend_amplitude         = 1.0;
  bool         measure_prolongation_div    = false;
  double       radius_in                   = 1.0;
  double       radius_out                  = 0.25;
  double       half_length                 = 2.0;
  double       transition_width            = 0.6;
  unsigned int axial_subdivisions          = 4;
  unsigned int pre_refine_hex              = 0;
  unsigned int simplex_divisions           = 6;
  unsigned int mapping_degree              = 2;
  unsigned int mapping_degree_coarse_grids = 1;

  double inlet_max_velocity  = 1.0;
  double kinematic_viscosity = 1.0;
  bool   use_gnn             = true;
  double viscosity_contrast  = 1000.0;
  double carreau_kappa       = 1.0;
  double carreau_lambda      = 2.0;
  double carreau_a           = 2.0;
  double carreau_n           = 0.25;

  double       abs_tol         = 1e-14;
  double       rel_tol         = 1e-6;
  double       abs_tol_newton  = 1e-12;
  double       rel_tol_newton  = 1e-6;
  unsigned int max_iter_linear = 500;
  unsigned int max_iter_newton = 30;

  bool                     use_div_penalty           = true;
  double                   div_penalty_factor        = 1.0;
  bool                     use_conti_penalty         = true;
  double                   conti_penalty_factor      = 1.0;
  PreconditionerProjection preconditioner_projection = PreconditionerProjection::InverseMassMatrix;
  SpatialDiscretization    spatial_discretization    = SpatialDiscretization::L2;
  VertexPatchData          patch_data_projection;
  MultigridSmoother        smoother_projection                = MultigridSmoother::Jacobi;
  PreconditionerSmoother   smoother_preconditioner_projection = PreconditionerSmoother::VertexPatch;
  unsigned int             smoother_iterations_projection     = 1;
  MultigridType            multigrid_type_projection          = MultigridType::phMG;
  PreconditionerMass       preconditioner_mass                = PreconditionerMass::PointJacobi;
  PreconditionerSmoother   smoother_preconditioner_momentum   = PreconditionerSmoother::PointJacobi;
  bool                     rotational_formulation             = true;
  bool                     pressure_dirichlet_bc_with_viscous_stress = false;
  unsigned int             order_pressure_extrapolation              = 2;

  double             grad_div_coefficient = 10.0;
  GradDivFormulation grad_div_formulation = GradDivFormulation::AugmentationExactPreconditioner;
  GradDivWeighting   grad_div_weighting   = GradDivWeighting::Viscosity;
  GradDivTransferCorrection     grad_div_transfer_correction = GradDivTransferCorrection::None;
  unsigned int                  grad_div_transfer_correction_iterations  = 2;
  bool                          penalty_terms_in_velocity_preconditioner = true;
  SchurComplementPreconditioner preconditioner_pressure_block =
    SchurComplementPreconditioner::CahouetChabard;
  bool                      pcd_reverse_ordering                   = false;
  bool                      iterative_solve_of_pressure_block      = false;
  MultigridType             multigrid_type_pressure_block          = MultigridType::cphMG;
  MultigridCoarseGridSolver multigrid_coarse_solver_pressure_block = MultigridCoarseGridSolver::CG;
  MultigridCoarseGridDirectSolver multigrid_coarse_direct_solver_pressure_block =
    MultigridCoarseGridDirectSolver::PETScMUMPS;
  MultigridType             multigrid_type_velocity_block = MultigridType::phMG;
  MultigridCoarseGridSolver multigrid_coarse_solver_velocity_block =
    MultigridCoarseGridSolver::Direct;
  MultigridCoarseGridDirectSolver multigrid_coarse_direct_solver_velocity_block =
    MultigridCoarseGridDirectSolver::PETScMUMPS;
  MultigridSmoother      smoother_velocity_block = MultigridSmoother::GMRES;
  PreconditionerSmoother smoother_preconditioner_velocity_block =
    PreconditionerSmoother::VertexPatch;
  unsigned int      smoother_iterations_velocity_block = 2;
  VertexPatchData   patch_data;
  bool              print_newton_iterations             = false;
  unsigned int      update_prec_newton                  = 5;
  double            update_prec_krylov_factor           = 0.0;
  unsigned int      update_prec_ts                      = 1;
  unsigned int      update_prec_ts_projection           = 0;
  double            update_prec_iteration_growth_factor = 0.0;
  double            update_prec_cost_factor             = 0.0;
  bool              print_preconditioner_updates        = false;
  std::string       save_solution_file;
  std::string       load_reference_file;
  std::string       load_frozen_state_file;
  Grid<dim> const * grid_ptr = nullptr;
};

} // namespace IncNS
} // namespace ExaDG

#include <exadg/incompressible_navier_stokes/user_interface/implement_get_application.h>

#endif /* APPLICATIONS_INCOMPRESSIBLE_NAVIER_STOKES_POLYMER_CONTRACTION_APPLICATION_H_ */
