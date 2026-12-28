/*  ______________________________________________________________________
 *
 *  ExaDG - High-Order Discontinuous Galerkin for the Exa-Scale
 *
 *  Copyright (C) 2023 by the ExaDG authors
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

#ifndef APPLICATIONS_INCOMPRESSIBLE_NAVIER_STOKES_NAVIER_STOKES_MANUFACTURED_APPLICATION_H_
#define APPLICATIONS_INCOMPRESSIBLE_NAVIER_STOKES_NAVIER_STOKES_MANUFACTURED_APPLICATION_H_

// ExaDG
#include <exadg/grid/hyper_rectangle.h>
#include <exadg/grid/mesh_movement_functions.h>
#include <exadg/grid/periodic_box.h>
#include <exadg/matrix_free/integrators_mixed.h>

namespace ExaDG
{
namespace IncNS
{
/*
 * Type of boundary conditions enforced.
 */
enum class BoundaryCondition
{
  MixedDirichletNeumann,
  PureDirichlet,
  PureNeumann,
  Periodic
};

/*
 * Manufactured solution for incompressible flow of a generalized Newtonian fluid in a hypercube.
 * (Navier-)Stokes equations, where the convective term may be disabled
 * u     ... velocity vector
 * p     ... kinematic pressure
 * nu    ... kinematic viscosity
 * rho   ... density
 * f     ... body force vector
 * sigma ... Cauchy stress
 *
 * d/dt(u) + (grad(u)) * u - 1/rho * div(sigma) = f
 *
 * with
 *
 * sigma := -p * I + 2 * nu * sym_grad(u)
 *
 * such that with variable viscosity we have
 *
 * d/dt(u) + (grad(u)) * u + grad(p) - nu * div(grad(u)) - 2 * sym_grad(u) * grad(nu) = f
 *
 * In 2D, we derive a solution by setting
 *
 * u1 = sin(x) * cos(y) * cos(t)
 *
 * p  = cos(x) * cos(y) * cos(t)
 *
 * and derive
 *
 * u2 = -cos(t) * cos(x) * sin(y)
 *
 * shear_rate := sqrt(2 * sym_grad(u) : sym_grad(u)) = 2 cos(t) * cos(x) * cos(y)
 *
 * and insert into the generalized Carreau-Yasuda law
 *
 * nu := nu_oo + (nu_0 - nu_oo) * [kappa + (lambda*shear_rate)^a]^[(n-1)/a]
 *
 * to derive a suitable body force vector f from the momentum balance equation.
 *
 * In 3D, we set
 *
 * u1 =      sin(x) * cos(y) * cos(z) * cos(t)
 * u2 =      cos(x) * sin(y) * cos(z) * cos(t)
 * u3 = -2 * cos(x) * cos(y) * sin(z) * cos(t)
 *
 * p  = cos(x) * cos(y) * cos(z) * cos(t)
 *
 * and obtain f in the same way.
 */

/*
 * Products of sine and cosine functions in the solution in 3D.
 */
template<int dim>
class ManufacturedSolution3D
{
public:
  ManufacturedSolution3D(dealii::Point<dim> const & p, double const time) : p(p), time(time)
  {
  }

  // partial derivative of a velocity component, where `derivatives` contains
  // the order of the derivative in each direction
  double
  velocity(unsigned int const component, std::array<unsigned int, dim> const & derivatives) const
  {
    double result = (component == 2) ? -2.0 : 1.0;
    for(unsigned int d = 0; d < dim; ++d)
      result *= derivative(p[d], d == component, derivatives[d]);
    return result * std::cos(time);
  }

  double
  velocity(unsigned int const component) const
  {
    return velocity(component, {});
  }

  double
  velocity_time_derivative(unsigned int const component) const
  {
    double result = (component == 2) ? -2.0 : 1.0;
    for(unsigned int d = 0; d < dim; ++d)
      result *= derivative(p[d], d == component, 0);
    return -result * std::sin(time);
  }

  dealii::Tensor<2, dim>
  velocity_gradient() const
  {
    dealii::Tensor<2, dim> gradient;
    for(unsigned int c = 0; c < dim; ++c)
    {
      for(unsigned int d = 0; d < dim; ++d)
      {
        std::array<unsigned int, dim> derivatives = {};
        derivatives[d] += 1;
        gradient[c][d] = velocity(c, derivatives);
      }
    }
    return gradient;
  }

  // hessian[c][d][e] is the derivative of component c in directions d and e
  dealii::Tensor<3, dim>
  velocity_hessian() const
  {
    dealii::Tensor<3, dim> hessian;
    for(unsigned int c = 0; c < dim; ++c)
    {
      for(unsigned int d = 0; d < dim; ++d)
      {
        for(unsigned int e = 0; e < dim; ++e)
        {
          std::array<unsigned int, dim> derivatives = {};
          derivatives[d] += 1;
          derivatives[e] += 1;
          hessian[c][d][e] = velocity(c, derivatives);
        }
      }
    }
    return hessian;
  }

  double
  pressure() const
  {
    double result = std::cos(time);
    for(unsigned int d = 0; d < dim; ++d)
      result *= std::cos(p[d]);
    return result;
  }

  dealii::Tensor<1, dim>
  pressure_gradient() const
  {
    dealii::Tensor<1, dim> gradient;
    for(unsigned int i = 0; i < dim; ++i)
    {
      gradient[i] = std::cos(time);
      for(unsigned int d = 0; d < dim; ++d)
        gradient[i] *= derivative(p[d], false, d == i ? 1 : 0);
    }
    return gradient;
  }

private:
  // derivative of the given order of sin(x) or cos(x)
  static double
  derivative(double const x, bool const is_sine, unsigned int const order)
  {
    switch((order + (is_sine ? 0 : 1)) % 4)
    {
      case 0:
        return std::sin(x);
      case 1:
        return std::cos(x);
      case 2:
        return -std::sin(x);
      default:
        return -std::cos(x);
    }
  }

  dealii::Point<dim> const p;
  double const             time;
};

template<int dim>
class AnalyticalSolutionVelocity : public dealii::Function<dim>
{
public:
  AnalyticalSolutionVelocity() : dealii::Function<dim>(dim, 0.0)
  {
  }

  double
  value(dealii::Point<dim> const & p, unsigned int const component = 0) const final
  {
    if(dim == 3)
      return ManufacturedSolution3D<dim>(p, this->get_time()).velocity(component);

    double const t     = this->get_time();
    double const x     = p[0];
    double const y     = p[1];
    double const sin_x = std::sin(x);
    double const sin_y = std::sin(y);
    double const cos_x = std::cos(x);
    double const cos_y = std::cos(y);
    double const cos_t = std::cos(t);

    if(component == 0)
      return sin_x * cos_y * cos_t;
    else if(component == 1)
      return -cos_t * cos_x * sin_y;
    else
    {
      AssertThrow(component < 2, dealii::ExcMessage("Manufactured solution only valid for 2D."));
      return 0.0;
    }
  }
};


template<int dim>
class AnalyticalSolutionPressure : public dealii::Function<dim>
{
public:
  AnalyticalSolutionPressure() : dealii::Function<dim>(1, 0.0)
  {
  }

  double
  value(dealii::Point<dim> const & p, unsigned int const /*component*/) const final
  {
    if(dim == 3)
      return ManufacturedSolution3D<dim>(p, this->get_time()).pressure();

    double const t     = this->get_time();
    double const x     = p[0];
    double const y     = p[1];
    double const cos_x = std::cos(x);
    double const cos_y = std::cos(y);
    double const cos_t = std::cos(t);

    return cos_x * cos_y * cos_t;
  }
};

template<int dim>
class NeumannBoundaryVelocity : public FunctionWithNormal<dim>
{
public:
  NeumannBoundaryVelocity(FormulationViscousTerm const & formulation_viscous_term)
    : FunctionWithNormal<dim>(dim, 0.0), formulation_viscous_term(formulation_viscous_term)
  {
  }

  double
  value(dealii::Point<dim> const & p, unsigned int const component = 0) const final
  {
    /*
     * This is the kinematic traction vector t obtained via integration by
     * parts of the stress term yielding for the stress-divergence formulation
     *
     * t = (-p * I + 2 * nu * sym_grad(u)) * n
     *
     * or using pseudo-tractions in the Laplacian formulation
     *
     * t* := (-p * I + nu * grad(u)) * n
     *
     * where the pressure contribution is considered in the pressure operator.
     * The viscous operator expects h = F(u) * n with F(u) = F_nu(u) / nu (see
     * weak_boundary_conditions.h), i.e., the viscous traction divided by the
     * (variable) viscosity.
     */

    double const t     = this->get_time();
    double const x     = p[0];
    double const y     = p[1];
    double const sin_x = std::sin(x);
    double const sin_y = std::sin(y);
    double const cos_x = std::cos(x);
    double const cos_y = std::cos(y);
    double const cos_t = std::cos(t);

    double const du1_dx = cos_x * cos_y * cos_t;
    double const du1_dy = -sin_x * sin_y * cos_t;
    double const du2_dx = cos_t * sin_x * sin_y;
    double const du2_dy = -cos_t * cos_x * cos_y;

    dealii::Tensor<2, dim> grad_u;
    if(dim == 3)
    {
      grad_u = ManufacturedSolution3D<dim>(p, t).velocity_gradient();
    }
    else
    {
      grad_u[0][0] = du1_dx;
      grad_u[0][1] = du1_dy;
      grad_u[1][0] = du2_dx;
      grad_u[1][1] = du2_dy;
    }

    dealii::Tensor<1, dim> const normal = this->get_normal_vector();

    dealii::Tensor<1, dim> traction = grad_u * normal;

    if(formulation_viscous_term == FormulationViscousTerm::DivergenceFormulation)
    {
      traction += transpose(grad_u) * normal;
    }

    return traction[component];
  }

private:
  FormulationViscousTerm const formulation_viscous_term;
};

template<int dim>
class RightHandSide : public dealii::Function<dim>
{
public:
  RightHandSide(bool const                            include_convective_term,
                double const &                        nu_oo,
                GeneralizedNewtonianModelData const & data)
    : dealii::Function<dim>(dim, 0.0),
      include_convective_term(include_convective_term),
      nu_oo(nu_oo),
      data(data)
  {
  }

  double
  value(dealii::Point<dim> const & p, unsigned int const component = 0) const final
  {
    if(dim == 3)
      return value_3d(p)[component];

    /*
     * The solution laid out above is inserted into the momentum balance
     * equation to derive the vector f on the right-hand side.
     *
     * f = d/dt(u) + (grad(u)) * u + grad(p)
     *     - nu * div(grad(u)) - 2 * sym_grad(u) * grad(nu)
     */

    double const t     = this->get_time();
    double const x     = p[0];
    double const y     = p[1];
    double const sin_x = std::sin(x);
    double const sin_y = std::sin(y);
    double const cos_x = std::cos(x);
    double const cos_y = std::cos(y);
    double const sin_t = std::sin(t);
    double const cos_t = std::cos(t);

    double const u1 = sin_x * cos_y * cos_t;
    double const u2 = -cos_t * cos_x * sin_y;

    double const du1_dt = -sin_x * cos_y * sin_t;
    double const du1_dx = cos_x * cos_y * cos_t;
    double const du1_dy = -sin_x * sin_y * cos_t;
    double const du2_dt = sin_t * cos_x * sin_y;
    double const du2_dx = cos_t * sin_x * sin_y;
    double const du2_dy = -cos_t * cos_x * cos_y;

    double const du1_dxx = -sin_x * cos_y * cos_t;
    double const du1_dyy = -sin_x * cos_y * cos_t;
    double const du2_dxx = cos_t * cos_x * sin_y;
    double const du2_dyy = cos_t * cos_x * sin_y;

    double const dp_dx = -sin_x * cos_y * cos_t;
    double const dp_dy = -cos_x * sin_y * cos_t;

    dealii::Tensor<2, dim> grad_u;
    grad_u[0][0] = du1_dx;
    grad_u[0][1] = du1_dy;
    grad_u[1][0] = du2_dx;
    grad_u[1][1] = du2_dy;

    dealii::Tensor<1, dim> div_grad_u;
    div_grad_u[0] = du1_dxx + du1_dyy;
    div_grad_u[1] = du2_dxx + du2_dyy;

    // add time derivative terms
    dealii::Tensor<1, dim> rhs;
    rhs[0] += du1_dt;
    rhs[1] += du2_dt;

    // convective term
    if(include_convective_term)
    {
      dealii::Tensor<1, dim> u;
      u[0] = u1;
      u[1] = u2;
      rhs += grad_u * u;
    }

    // pressure gradient
    rhs[0] += dp_dx;
    rhs[1] += dp_dy;

    // velocity Laplacian respecting the rheological law to obtain the kinematic viscosity
    double const shear_rate = 2.0 * cos_t * cos_x * cos_y;
    double const kinematic_viscosity =
      nu_oo +
      data.viscosity_margin *
        std::pow(data.kappa + std::pow(data.lambda * shear_rate, data.a), (data.n - 1.0) / data.a);
    rhs -= kinematic_viscosity * div_grad_u;

    // viscous term from variable viscosity
    dealii::Tensor<1, dim> grad_nu;
    grad_nu[0] = -2.0 * cos_t * sin_x * cos_y; // d_shear_rate_dx
    grad_nu[1] = -2.0 * cos_t * cos_x * sin_y; // d_shear_rate_dy
    grad_nu *= data.lambda * (data.n - 1) * std::pow(data.lambda * shear_rate, data.a - 1.0) *
               data.viscosity_margin *
               std::pow(data.kappa + std::pow(data.lambda * shear_rate, data.a),
                        (data.n - 1.0 - data.a) / data.a);

    rhs -= (grad_u + transpose(grad_u)) * grad_nu;

    AssertThrow(component < 2, dealii::ExcMessage("Manufactured solution only valid for 2D."));

    return rhs[component];
  }

private:
  dealii::Tensor<1, dim>
  value_3d(dealii::Point<dim> const & p) const
  {
    ManufacturedSolution3D<dim> const solution(p, this->get_time());

    dealii::Tensor<2, dim> const grad_u  = solution.velocity_gradient();
    dealii::Tensor<3, dim> const hessian = solution.velocity_hessian();

    dealii::Tensor<1, dim> u, div_grad_u, rhs;
    for(unsigned int c = 0; c < dim; ++c)
    {
      u[c]   = solution.velocity(c);
      rhs[c] = solution.velocity_time_derivative(c);
      for(unsigned int d = 0; d < dim; ++d)
        div_grad_u[c] += hessian[c][d][d];
    }

    if(include_convective_term)
      rhs += grad_u * u;

    rhs += solution.pressure_gradient();

    // shear_rate = sqrt(2 * sym_grad(u) : sym_grad(u))
    dealii::Tensor<2, dim> const sym_grad_u = 0.5 * (grad_u + transpose(grad_u));
    double const                 shear_rate = std::sqrt(2.0) * sym_grad_u.norm();

    double const factor = data.kappa + std::pow(data.lambda * shear_rate, data.a);
    double const kinematic_viscosity =
      nu_oo + data.viscosity_margin * std::pow(factor, (data.n - 1.0) / data.a);
    rhs -= kinematic_viscosity * div_grad_u;

    // viscous term from variable viscosity
    if(data.viscosity_margin != 0.0 and shear_rate > 0.0)
    {
      dealii::Tensor<1, dim> grad_nu;
      for(unsigned int k = 0; k < dim; ++k)
      {
        for(unsigned int c = 0; c < dim; ++c)
          for(unsigned int d = 0; d < dim; ++d)
            grad_nu[k] += 2.0 * sym_grad_u[c][d] * hessian[c][d][k] / shear_rate;
      }
      grad_nu *= data.viscosity_margin * (data.n - 1.0) * data.lambda *
                 std::pow(data.lambda * shear_rate, data.a - 1.0) *
                 std::pow(factor, (data.n - 1.0 - data.a) / data.a);

      rhs -= 2.0 * sym_grad_u * grad_nu;
    }

    return rhs;
  }

  bool const                    include_convective_term;
  double const                  nu_oo;
  GeneralizedNewtonianModelData data;
};

template<int dim, typename Number>
class PostProcessorManufactured : public PostProcessor<dim, Number>
{
public:
  typedef PostProcessor<dim, Number> Base;
  typedef typename Base::VectorType  VectorType;
  typedef typename Base::Operator    Operator;

  PostProcessorManufactured(PostProcessorData<dim> const & pp_data,
                            MPI_Comm const &               comm,
                            bool const                     calculate_mass,
                            double const                   t_end)
    : Base(pp_data, comm),
      calculate_mass_conservation(calculate_mass),
      end_time(t_end),
      pcout(std::cout, dealii::Utilities::MPI::this_mpi_process(comm) == 0)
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

    if(not calculate_mass_conservation or op_ptr == nullptr or
       std::abs(time - end_time) > 1.e-12 * std::max(1.0, std::abs(end_time)))
      return;

    auto const &       mf       = op_ptr->get_matrix_free();
    unsigned int const dof_idx  = op_ptr->get_dof_index_velocity();
    unsigned int const quad_idx = op_ptr->get_quad_index_velocity_standard();

    VectorType u_gh;
    mf.initialize_dof_vector(u_gh, dof_idx);
    u_gh.copy_locally_owned_data_from(velocity);
    u_gh.update_ghost_values();

    CellIntegratorMixed<dim, dim, Number> cell_eval_mixed(mf, dof_idx, quad_idx);
    double                                div_sq = 0.0;
    for(unsigned int cell = 0; cell < mf.n_cell_batches(); ++cell)
    {
      cell_eval_mixed.reinit(cell);
      CellIntegrator<dim, dim, Number> & cell_eval = cell_eval_mixed.get();
      cell_eval.read_dof_values(u_gh);
      cell_eval.evaluate(dealii::EvaluationFlags::gradients);
      auto acc = dealii::make_vectorized_array<Number>(0.0);
      for(unsigned int q = 0; q < cell_eval.n_q_points; ++q)
      {
        auto const d = cell_eval.get_divergence(q);
        acc += cell_eval.JxW(q) * d * d;
      }
      for(unsigned int v = 0; v < mf.n_active_entries_per_cell_batch(cell); ++v)
        div_sq += static_cast<double>(acc[v]);
    }

    FaceIntegratorMixed<dim, dim, Number> face_m_mixed(mf, true, dof_idx, quad_idx);
    FaceIntegratorMixed<dim, dim, Number> face_p_mixed(mf, false, dof_idx, quad_idx);
    double                                jump_sq = 0.0;
    for(unsigned int face = 0; face < mf.n_inner_face_batches(); ++face)
    {
      face_m_mixed.reinit(face);
      face_p_mixed.reinit(face);
      FaceIntegrator<dim, dim, Number> & face_m = face_m_mixed.get();
      FaceIntegrator<dim, dim, Number> & face_p = face_p_mixed.get();
      face_m.read_dof_values(u_gh);
      face_p.read_dof_values(u_gh);
      face_m.evaluate(dealii::EvaluationFlags::values);
      face_p.evaluate(dealii::EvaluationFlags::values);
      auto acc = dealii::make_vectorized_array<Number>(0.0);
      for(unsigned int q = 0; q < face_m.n_q_points; ++q)
      {
        auto const jn = (face_m.get_value(q) - face_p.get_value(q)) * face_m.normal_vector(q);
        acc += face_m.JxW(q) * jn * jn;
      }
      for(unsigned int v = 0; v < mf.n_active_entries_per_face_batch(face); ++v)
        jump_sq += static_cast<double>(acc[v]);
    }

    double const div_l2  = std::sqrt(dealii::Utilities::MPI::sum(div_sq, this->mpi_comm));
    double const jump_l2 = std::sqrt(dealii::Utilities::MPI::sum(jump_sq, this->mpi_comm));

    pcout << "  Broken ||div u||_L2:    " << std::scientific << std::setprecision(8) << div_l2
          << std::endl
          << "  Interior ||[[u.n]]||_L2: " << jump_l2 << std::endl;
  }

private:
  bool const                 calculate_mass_conservation;
  double const               end_time;
  dealii::ConditionalOStream pcout;
  Operator const *           op_ptr = nullptr;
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

    prm.enter_subsection("Application");
    {
      // clang-format off
      prm.add_parameter("TriangulationType",                   triangulation_type,                                "Type of triangulation.");
      prm.add_parameter("ElementType",                         element_type,                                      "Element type: Hypercube, Simplex, or Mixed.");
      prm.add_parameter("SpatialDiscretization",               spatial_discretization,                            "Spatial discretization: L2 or HDIV.");
      prm.add_parameter("DegreePressure",                      degree_pressure,                                   "Pressure degree: MixedOrder (k - 1) or EqualOrder (k).");
      prm.add_parameter("MoveGrid",                            move_grid,                                         "Should the grid be deformed over time?");
      prm.add_parameter("WriteRestart",                        write_restart,                                     "Should restart files be written?");
      prm.add_parameter("ReadRestart",                         read_restart,                                      "Is this a restarted simulation?");
      prm.add_parameter("RestartIdenticalDiscretization",      restart_identical_discretization,                  "Is the discretization the same as in the restart files?", dealii::Patterns::Bool());
      prm.add_parameter("InverseMassType",                     inverse_mass_type,                                 "Implementation of the inverse mass operators.");
      prm.add_parameter("MultigridCoarseGridAMG",              multigrid_coarse_grid_amg,                         "Use AMG as coarse grid solver of all multigrid preconditioners.", dealii::Patterns::Bool());
      prm.add_parameter("PreconditionerPressureBlock",         preconditioner_pressure_block,                     "Schur-complement preconditioner of the coupled solver, None for the default.");
      prm.add_parameter("TurbulenceModel",                     turbulence_model,                                  "Turbulence model, Undefined for none.");
      prm.add_parameter("IncludeConvectiveTerm",               include_convective_term,                           "Include the nonlinear convective term.",          dealii::Patterns::Bool());
      prm.add_parameter("BoundaryCondition",                   boundary_condition,                                "Boundary conditions enforced.");
      prm.add_parameter("StartTime",                           start_time,                                        "Simulation start time.",                          dealii::Patterns::Double());
      prm.add_parameter("EndTime",                             end_time,                                          "Simulation end time.",                            dealii::Patterns::Double());
      prm.add_parameter("IntervalStart",                       interval_start,                                    "Hypercube domain start.",                         dealii::Patterns::Double());
      prm.add_parameter("IntervalEnd",                         interval_end,                                      "Hypercube domain end.",                           dealii::Patterns::Double());
      prm.add_parameter("Density",                             density,                                           "Incompressible model: density.",                  dealii::Patterns::Double());
      prm.add_parameter("KinematicViscosity",                  kinematic_viscosity,                               "Newtonian model: kinematic_viscosity.",           dealii::Patterns::Double());
      prm.add_parameter("UseGeneralizedNewtonianModel",        generalized_newtonian_model_data.is_active,        "Use generalized Newtonian or Newtonian model.",   dealii::Patterns::Bool());
      prm.add_parameter("FormulationViscousTerm",              formulation_viscous_term,                          "Formulation of the viscous term.");
      prm.add_parameter("TemporalDiscretization",              temporal_discretization,                           "Temporal discretization.");
      prm.add_parameter("TreatmentOfConvectiveTerm",           treatment_of_convective_term,                      "Treatment of the convective term.");
      prm.add_parameter("TreatmentOfVariableViscosity",        treatment_of_variable_viscosity,                   "Treatment of the variable viscosity.");
      prm.add_parameter("ApplyLerayProjection",                apply_leray_projection,                            "Consistent splitting: apply the Leray projection.", dealii::Patterns::Bool());
      prm.add_parameter("DivergenceErrorCorrection",           divergence_error_correction,                       "Dual and consistent splitting: correct the divergence error.", Patterns::Enum<DivergenceErrorCorrection>());
      prm.add_parameter("RotationalFormulation",               rotational_formulation,                            "Pressure-correction: use rotational formulation.",  dealii::Patterns::Bool());
      prm.add_parameter("IncrementalPenaltyStep",              incremental_penalty_step,                          "Incremental separate step for the penalty terms.",  dealii::Patterns::Bool());
      prm.add_parameter("PenaltyTermsInSeparateStep",          penalty_terms_in_separate_step,                    "Penalty terms in a separate step instead of the momentum equation.", dealii::Patterns::Bool());
      prm.add_parameter("UseDivergencePenaltyHDIV",            use_divergence_penalty_hdiv,                       "HDIV splitting: enable divergence penalty step.",   dealii::Patterns::Bool());
      prm.add_parameter("DivergencePenaltyFactor",             divergence_penalty_factor,                         "Factor of the divergence penalty parameter.",      dealii::Patterns::Double(0.0));
      prm.add_parameter("MultigridProjection",                 multigrid_projection,                              "Multigrid preconditioner for the projection step.", dealii::Patterns::Bool());
      prm.add_parameter("UpdatePreconditionerProjectionEveryTimeSteps", update_preconditioner_projection_every_time_steps, "Update the projection preconditioner every N time steps.", dealii::Patterns::Integer(1));
      prm.add_parameter("PatchSolverProjection",               patch_data_projection.solver,                      "Vertex patch solver of the projection multigrid.");
      prm.add_parameter("CalculateMassConservation",           calculate_mass_conservation,                       "Print final broken divergence and normal-jump L2 norms.", dealii::Patterns::Bool());
      prm.add_parameter("GeneralizedNewtonianViscosityMargin", generalized_newtonian_model_data.viscosity_margin, "Generalized Newtonian models: viscosity margin.", dealii::Patterns::Double());
      prm.add_parameter("GeneralizedNewtonianKappa",           generalized_newtonian_model_data.kappa,            "Generalized Newtonian models: kappa.",            dealii::Patterns::Double());
      prm.add_parameter("GeneralizedNewtonianLambda",          generalized_newtonian_model_data.lambda,           "Generalized Newtonian models: lambda.",           dealii::Patterns::Double());
      prm.add_parameter("GeneralizedNewtonianA",               generalized_newtonian_model_data.a,                "Generalized Newtonian models: a.",                dealii::Patterns::Double());
      prm.add_parameter("GeneralizedNewtonianN",               generalized_newtonian_model_data.n,                "Generalized Newtonian models: n.",                dealii::Patterns::Double());
      prm.add_parameter("TimeStepSize",                        time_step_size,                                    "Time step size, values <= 0 use (EndTime - StartTime) / 20.", dealii::Patterns::Double());
      prm.add_parameter("OrderTimeIntegrator",                 order_time_integrator,                             "Order of the BDF time integrator.",               dealii::Patterns::Integer(1, 3));
      prm.add_parameter("ComputeConvergenceTable",             compute_convergence_table,                         "Compute a convergence table from all runs in the output directory.", dealii::Patterns::Bool());
      prm.add_parameter("InitialGuessTypePressurePoisson",     initial_guess_type_pressure_poisson,               "Initial guess of the pressure Poisson solver.");
      prm.add_parameter("InitialGuessTypeMomentum",            initial_guess_type_momentum,                       "Initial guess of the momentum solver.");
      prm.add_parameter("InitialGuessTypeCoupled",             initial_guess_type_coupled,                        "Initial guess of the coupled solver.");
      prm.add_parameter("RelTolReference",                     rel_tol_reference,                                 "Reference of the relative tolerances of the linear solvers.");
      prm.add_parameter("NVectorsProjectionPressurePoisson",   n_vectors_projection_pressure_poisson,             "Number of previous pressures used by the projection initial guess.", dealii::Patterns::Integer(0));
      prm.add_parameter("NVectorsProjectionMomentum",          n_vectors_projection_momentum,                     "Number of previous velocities used by the projection initial guess.", dealii::Patterns::Integer(0));
      prm.add_parameter("EpsProjectionPressurePoisson",        eps_projection_pressure_poisson,                   "Relative tolerance dropping linearly dependent pressures from the projection.", dealii::Patterns::Double(0.0));
      prm.add_parameter("EpsProjectionMomentum",               eps_projection_momentum,                           "Relative tolerance dropping linearly dependent velocities from the projection.", dealii::Patterns::Double(0.0));
      prm.add_parameter("StoreProductsProjectionPressurePoisson", store_products_projection_pressure_poisson,       "Store the operator products of the projection initial guess.", dealii::Patterns::Bool());
      prm.add_parameter("StoreProductsProjectionMomentum",     store_products_projection_momentum,                "Store the operator products of the projection initial guess.", dealii::Patterns::Bool());
      // clang-format off
    }
    prm.leave_subsection();
  }

private:
  void
  set_parameters() final
  {
    // MATHEMATICAL MODEL
    this->param.problem_type = ProblemType::Unsteady;
    this->param.equation_type =
      include_convective_term ? EquationType::NavierStokes : EquationType::Stokes;

    this->param.formulation_convective_term = FormulationConvectiveTerm::ConvectiveFormulation;

    this->param.formulation_viscous_term = formulation_viscous_term;
    this->param.right_hand_side          = true;

    // ALE
    this->param.ale_formulation                     = move_grid;
    this->param.mesh_movement_type                  = MeshMovementType::Function;
    this->param.neumann_with_variable_normal_vector = true;

    // PHYSICAL QUANTITIES
    this->param.start_time = start_time;
    this->param.end_time   = end_time;
    this->param.viscosity  = kinematic_viscosity;
    this->param.density    = density;


    // TEMPORAL DISCRETIZATION
    this->param.solver_type                   = SolverType::Unsteady;
    this->param.temporal_discretization       = temporal_discretization;
    this->param.calculation_of_time_step_size = TimeStepCalculation::UserSpecified;
    this->param.time_step_size                = time_step_size > 0.0 ? time_step_size : std::abs(end_time - start_time) / 20;
    this->param.order_time_integrator         = order_time_integrator;
    this->param.start_with_low_order          = false; // true;

    // output of solver information
    this->param.solver_info_data.interval_time =
      (this->param.end_time - this->param.start_time) / 10;


    // SPATIAL DISCRETIZATION
    this->param.spatial_discretization      = spatial_discretization;
    this->param.grid.triangulation_type     = triangulation_type;
    this->param.grid.element_type           = element_type;
    if(element_type != ElementType::Hypercube)
      this->param.grid.create_coarse_triangulations = true;
    this->param.mapping_degree              = this->param.degree_u;
    this->param.mapping_degree_coarse_grids = this->param.mapping_degree;
    this->param.degree_p                    = degree_pressure;

    // convective term
    this->param.treatment_of_convective_term = treatment_of_convective_term;
    if(this->param.formulation_convective_term == FormulationConvectiveTerm::DivergenceFormulation)
      this->param.upwind_factor = 0.5;

    // viscous term
    this->param.IP_formulation_viscous = InteriorPenaltyFormulation::SIPG;

    // gradient term
    this->param.gradp_integrated_by_parts = true;
    this->param.gradp_use_boundary_data   = true;
    this->param.gradp_formulation         = FormulationPressureGradientTerm::Weak;

    // divergence term
    this->param.divu_integrated_by_parts = true;
    this->param.divu_use_boundary_data   = true;
    this->param.divu_formulation         = FormulationVelocityDivergenceTerm::Weak;

    // pressure level is undefined
    if(boundary_condition == BoundaryCondition::PureDirichlet or boundary_condition == BoundaryCondition::Periodic)
      this->param.adjust_pressure_level = AdjustPressureLevel::ApplyAnalyticalMeanValue;

    // div-div and continuity penalty terms
    this->param.use_divergence_penalty =
      (spatial_discretization == SpatialDiscretization::L2) or
      (use_divergence_penalty_hdiv and
       temporal_discretization != TemporalDiscretization::BDFCoupledSolution);
    this->param.divergence_penalty_factor = divergence_penalty_factor;
    this->param.use_continuity_penalty               = spatial_discretization == SpatialDiscretization::L2;
    this->param.continuity_penalty_use_boundary_data       = true;
    this->param.apply_penalty_terms_in_postprocessing_step = penalty_terms_in_separate_step;
    this->param.incremental_penalty_step                   = incremental_penalty_step;

    // TURBULENCE
    this->param.turbulence_model_data.is_active =
      turbulence_model != TurbulenceEddyViscosityModel::Undefined;
    this->param.turbulence_model_data.turbulence_model = turbulence_model;
    this->param.turbulence_model_data.constant =
      turbulence_model == TurbulenceEddyViscosityModel::Smagorinsky ? 0.165 :
      turbulence_model == TurbulenceEddyViscosityModel::Vreman      ? 0.28 :
      turbulence_model == TurbulenceEddyViscosityModel::WALE        ? 0.50 :
                                                                      1.35;

    this->param.treatment_of_variable_viscosity = treatment_of_variable_viscosity;

    // GENERALIZED NEWTONIAN MODEL
    generalized_newtonian_model_data.generalized_newtonian_model =
      GeneralizedNewtonianViscosityModel::GeneralizedCarreauYasuda;
    this->param.generalized_newtonian_model_data = generalized_newtonian_model_data;

    if(this->param.turbulence_model_data.is_active || generalized_newtonian_model_data.is_active)
    {
      this->param.use_cell_based_face_loops = false;
      this->param.quad_rule_linearization   = QuadratureRuleLinearization::Standard;
    }

    // RESTART
    this->param.restarted_simulation       = read_restart;
    this->param.restart_data.write_restart = write_restart;
    // write restart every 40% of the simulation time
    this->param.restart_data.n_snapshots_keep = 10;
    this->param.restart_data.interval_time = (this->param.end_time - this->param.start_time) * 0.5;
    this->param.restart_data.interval_time_start =
      (this->param.end_time - this->param.start_time) * 0.5;
    this->param.restart_data.interval_time_end =
      (this->param.end_time - this->param.start_time) * 1.0;
    this->param.restart_data.directory_coarse_triangulation = this->output_parameters.directory;
    this->param.restart_data.directory                      = this->output_parameters.directory;
    this->param.restart_data.filename            = this->output_parameters.filename + "_restart";
    this->param.restart_data.interval_wall_time  = 1.e6;
    this->param.restart_data.interval_time_steps = 1e8;

    this->param.restart_data.discretization_identical                        = restart_identical_discretization;
    this->param.restart_data.consider_mapping_write                          = move_grid;
    this->param.restart_data.consider_mapping_read_source                    = move_grid;
    this->param.restart_data.consider_restart_time_in_mesh_movement_function = true;

    this->param.restart_data.rpe_rtree_level            = 0;
    this->param.restart_data.rpe_tolerance_unit_cell    = 1e-2;
    this->param.restart_data.rpe_enforce_unique_mapping = false;

    // PROJECTION METHODS

    // pressure Poisson equation
    this->param.preconditioner_pressure_poisson = PreconditionerPressurePoisson::Multigrid;
    this->param.solver_data_pressure_poisson    = SolverData(1000, 1.e-12, 1.e-8, LinearSolver::CG);

    // projection step
    // inversion of the mass operator for HDIV: the splitting schemes apply it
    // in every time step, so its tolerance bounds the error per time step
    this->param.inverse_mass_operator.solver_data =
      SolverData(1000, 1.e-14, 1.e-12, LinearSolver::CG);
    this->param.solver_data_projection = SolverData(1000, 1.e-12, 1.e-8, LinearSolver::CG);
    this->param.preconditioner_projection =
      multigrid_projection        ? PreconditionerProjection::Multigrid :
      use_divergence_penalty_hdiv ? PreconditionerProjection::PointJacobi :
                                    PreconditionerProjection::InverseMassMatrix;
    this->param.update_preconditioner_projection = true;
    this->param.update_preconditioner_projection_every_time_steps =
      update_preconditioner_projection_every_time_steps;
    if(multigrid_projection)
    {
      // vertex patches contain the discrete divergence-free functions, which
      // the penalty term does not damp, see Arnold, Falk, Winther (2000)
      MultigridData & mg_data = this->param.multigrid_data_projection;
      mg_data.type            = MultigridType::phMG;
      mg_data.p_sequence      = PSequenceType::DecreaseByOne;
      mg_data.smoother_data.smoother          = MultigridSmoother::Jacobi;
      mg_data.smoother_data.preconditioner    = PreconditionerSmoother::VertexPatch;
      mg_data.smoother_data.iterations        = 1;
      mg_data.smoother_data.relaxation_factor = 1.0;
      mg_data.smoother_data.vertex_patch      = patch_data_projection;
      if(spatial_discretization == SpatialDiscretization::L2)
      {
        mg_data.type                         = MultigridType::cphMG;
        mg_data.smoother_data.smoother       = MultigridSmoother::Chebyshev;
        mg_data.smoother_data.preconditioner = PreconditionerSmoother::PointJacobi;
        mg_data.smoother_data.iterations     = 5;
      }
      mg_data.coarse_problem.solver         = MultigridCoarseGridSolver::CG;
      mg_data.coarse_problem.preconditioner = MultigridCoarseGridPreconditioner::PointJacobi;
      mg_data.coarse_problem.solver_data    = SolverData(1000, 1e-12, 1e-6);

      // h-transfer for HDIV needs the coarse triangulations
      if(spatial_discretization == SpatialDiscretization::HDIV)
        this->param.grid.create_coarse_triangulations = true;
    }

    // HIGH-ORDER DUAL SPLITTING SCHEME

    // formulations
    this->param.order_extrapolation_pressure_nbc =
      this->param.order_time_integrator <= 2 ? this->param.order_time_integrator : 2;

    // CONSISTENT SPLITTING SCHEME
    this->param.order_extrapolation_pressure_rhs = this->param.order_extrapolation_pressure_nbc;
    this->param.apply_leray_projection           = apply_leray_projection;
    this->param.divergence_error_correction      = divergence_error_correction;

    // momentum step of the consistent splitting scheme as the viscous step
    if(this->param.temporal_discretization == TemporalDiscretization::BDFDualSplitting or
       this->param.temporal_discretization == TemporalDiscretization::BDFConsistentSplitting)
    {
      LinearSolver const linear_solver = treatment_of_convective_term == TreatmentOfConvectiveTerm::Explicit ?
          LinearSolver::CG : LinearSolver::FGMRES;
      this->param.solver_data_momentum = SolverData(1e4, 1e-12, 1e-8, linear_solver, 100);
      // nonlinear tolerances above the residual reachable with the linear solver
      this->param.newton_solver_data_momentum = Newton::SolverData(100, 1.e-10, 1.e-6);
      this->param.preconditioner_momentum = MomentumPreconditioner::Multigrid;
      // as for the pressure-correction scheme, the viscosity changes in time
      this->param.update_preconditioner_momentum = true;
    }


    // PRESSURE-CORRECTION SCHEME

    // formulation
    this->param.order_pressure_extrapolation = this->param.order_time_integrator - 1;
    this->param.rotational_formulation       = rotational_formulation;

    // momentum step
    if(this->param.temporal_discretization == TemporalDiscretization::BDFPressureCorrection)
    {
      // Newton solver
      this->param.newton_solver_data_momentum = Newton::SolverData(100, 1.e-10, 1.e-6);

      // linear solver
      this->param.solver_data_momentum           = SolverData(1e4, 1.e-12, 1.e-8, LinearSolver::GMRES, 100);
      this->param.preconditioner_momentum        = MomentumPreconditioner::Multigrid;
      this->param.update_preconditioner_momentum = true;
    }

    if(this->param.preconditioner_momentum == MomentumPreconditioner::Multigrid)
    {
      // clang-format off
      this->param.multigrid_data_momentum.type       = spatial_discretization == SpatialDiscretization::L2 ?
        MultigridType::cphMG : MultigridType::pMG;
      this->param.multigrid_data_momentum.p_sequence = PSequenceType::DecreaseByOne;

      this->param.multigrid_operator_type_momentum                        = MultigridOperatorType::ReactionDiffusion;
      this->param.multigrid_data_momentum.smoother_data.iterations        = 5;
      this->param.multigrid_data_momentum.smoother_data.smoother          = MultigridSmoother::Chebyshev; // MultigridSmoother::Jacobi
      this->param.multigrid_data_momentum.smoother_data.relaxation_factor = 0.8; // Jacobi,    default: 0.8
      this->param.multigrid_data_momentum.smoother_data.smoothing_range   = 20;  // Chebyshev, default: 20
      // more iterations break down (NaN) on the small continuous `cphMG` levels in float
      this->param.multigrid_data_momentum.smoother_data.iterations_eigenvalue_estimation = 20; // Chebyshev, default: 20

      this->param.multigrid_data_momentum.coarse_problem.solver         = this->param.non_explicit_convective_problem() ? MultigridCoarseGridSolver::GMRES : MultigridCoarseGridSolver::CG; // MultigridCoarseGridSolver::AMG
      this->param.multigrid_data_momentum.coarse_problem.solver_data    = SolverData(1000, 1e-12, 1e-8, LinearSolver::Undefined, 30);
      this->param.multigrid_data_momentum.smoother_data.preconditioner  = PreconditionerSmoother::PointJacobi;
      this->param.multigrid_data_momentum.coarse_problem.preconditioner = MultigridCoarseGridPreconditioner::PointJacobi;
#ifdef DEAL_II_WITH_TRILINOS
      this->param.multigrid_data_momentum.coarse_problem.amg_data.ml_data.smoother_sweeps = 2;
      this->param.multigrid_data_momentum.coarse_problem.amg_data.ml_data.n_cycles        = 2;
      this->param.multigrid_data_momentum.coarse_problem.amg_data.ml_data.smoother_type   = "Chebyshev"; // "ILU"
      this->param.multigrid_data_momentum.coarse_problem.amg_data.ml_data.coarse_type     = "Amesos-KLU";
#endif
      // clang-format on
    }

    // COUPLED NAVIER-STOKES SOLVER

    // nonlinear solver (Newton solver)
    this->param.newton_solver_data_coupled = Newton::SolverData(100, 1.e-10, 1.e-6);

    // linear solver
    // abs_tol 1e-12 limits the pressure accuracy for a (linearly) implicit convective term
    this->param.solver_data_coupled = SolverData(1e4, 1.e-14, 1.e-8, LinearSolver::FGMRES, 100);

    // preconditioning linear solver
    this->param.preconditioner_coupled        = PreconditionerCoupled::BlockTriangular;
    this->param.update_preconditioner_coupled = true;

    // preconditioner velocity/momentum block
    this->param.iterative_solve_of_velocity_block = false;
    this->param.preconditioner_velocity_block     = MomentumPreconditioner::Multigrid;

    if(this->param.treatment_of_convective_term == TreatmentOfConvectiveTerm::Implicit &&
       include_convective_term == true)
      this->param.multigrid_operator_type_velocity_block =
        MultigridOperatorType::ReactionConvectionDiffusion;
    else
      this->param.multigrid_operator_type_velocity_block = MultigridOperatorType::ReactionDiffusion;
    this->param.multigrid_data_velocity_block.type =
      spatial_discretization == SpatialDiscretization::L2 ? MultigridType::cphMG :
                                                            MultigridType::pMG;
    this->param.multigrid_data_velocity_block.p_sequence = PSequenceType::DecreaseByOne;

    this->param.multigrid_data_velocity_block.smoother_data.smoother =
      MultigridSmoother::Chebyshev; // Jacobi; //Chebyshev; //GMRES;
    this->param.multigrid_data_velocity_block.smoother_data.preconditioner =
      PreconditionerSmoother::PointJacobi; ////BlockJacobi;
    this->param.multigrid_data_velocity_block.smoother_data.iterations        = 5;
    this->param.multigrid_data_velocity_block.smoother_data.relaxation_factor = 0.7;
    this->param.multigrid_data_velocity_block.coarse_problem.solver =
      MultigridCoarseGridSolver::GMRES;

    // preconditioner Schur-complement block
    if(this->param.treatment_of_convective_term == TreatmentOfConvectiveTerm::Explicit)
      this->param.preconditioner_pressure_block = SchurComplementPreconditioner::CahouetChabard;
    else
      this->param.preconditioner_pressure_block =
        SchurComplementPreconditioner::PressureConvectionDiffusion;

    this->param.iterative_solve_of_pressure_block        = false;
    this->param.multigrid_data_pressure_block.type       = MultigridType::cphMG;
    this->param.multigrid_data_pressure_block.p_sequence = PSequenceType::DecreaseByOne;

    this->param.multigrid_data_pressure_block.smoother_data.smoother =
      MultigridSmoother::Chebyshev; // Jacobi; //Chebyshev; //GMRES;
    this->param.multigrid_data_pressure_block.smoother_data.preconditioner =
      PreconditionerSmoother::PointJacobi; ////BlockJacobi;
    this->param.multigrid_data_pressure_block.smoother_data.iterations        = 5;
    this->param.multigrid_data_pressure_block.smoother_data.relaxation_factor = 0.7;
    this->param.multigrid_data_pressure_block.coarse_problem.solver =
      MultigridCoarseGridSolver::GMRES;

    if(preconditioner_pressure_block != SchurComplementPreconditioner::None)
      this->param.preconditioner_pressure_block = preconditioner_pressure_block;

    if(inverse_mass_type != InverseMassType::MatrixfreeOperator)
    {
      this->param.inverse_mass_operator.implementation_type       = inverse_mass_type;
      this->param.inverse_mass_preconditioner.implementation_type = inverse_mass_type;
    }

    if(multigrid_coarse_grid_amg)
    {
      for(MultigridData * mg_data : {&this->param.multigrid_data_pressure_poisson,
                                     &this->param.multigrid_data_projection,
                                     &this->param.multigrid_data_momentum,
                                     &this->param.multigrid_data_velocity_block,
                                     &this->param.multigrid_data_pressure_block})
      {
        mg_data->type                          = MultigridType::cphMG;
        mg_data->coarse_problem.solver         = MultigridCoarseGridSolver::AMG;
        mg_data->coarse_problem.preconditioner = MultigridCoarseGridPreconditioner::AMG;
      }
    }

    // INITIAL GUESSES AND RELATIVE TOLERANCES

    // after all `SolverData` above, since assigning a new `SolverData` resets
    // `rel_tol_reference`
    this->param.initial_guess_type_pressure_poisson   = initial_guess_type_pressure_poisson;
    this->param.initial_guess_type_momentum           = initial_guess_type_momentum;
    this->param.initial_guess_type_coupled            = initial_guess_type_coupled;
    this->param.n_vectors_projection_pressure_poisson = n_vectors_projection_pressure_poisson;
    this->param.n_vectors_projection_momentum         = n_vectors_projection_momentum;
    this->param.eps_projection_pressure_poisson       = eps_projection_pressure_poisson;
    this->param.eps_projection_momentum               = eps_projection_momentum;
    this->param.store_products_projection_pressure_poisson =
      store_products_projection_pressure_poisson;
    this->param.store_products_projection_momentum             = store_products_projection_momentum;
    this->param.solver_data_pressure_poisson.rel_tol_reference = rel_tol_reference;
    this->param.solver_data_projection.rel_tol_reference       = rel_tol_reference;
    this->param.solver_data_momentum.rel_tol_reference         = rel_tol_reference;
    this->param.solver_data_coupled.rel_tol_reference          = rel_tol_reference;
  }

  void
  create_grid(Grid<dim> &                                       grid,
              std::shared_ptr<dealii::Mapping<dim>> &           mapping,
              std::shared_ptr<MultigridMappings<dim, Number>> & multigrid_mappings) final
  {
    auto const lambda_create_triangulation = [&](dealii::Triangulation<dim, dim> & tria,
                                                 std::vector<dealii::GridTools::PeriodicFacePair<
                                                   typename dealii::Triangulation<
                                                     dim>::cell_iterator>> & periodic_face_pairs,
                                                 unsigned int const          global_refinements,
                                                 std::vector<unsigned int> const &
                                                   vector_local_refinements) {
      (void)vector_local_refinements;

      if(boundary_condition == BoundaryCondition::Periodic)
      {
        AssertThrow(
          this->param.grid.triangulation_type != TriangulationType::FullyDistributed,
          dealii::ExcMessage(
            "Periodic faces might not be applied correctly for TriangulationType::FullyDistributed. "
            "Try to use another triangulation type, or try to fix these limitations in ExaDG or deal.II."));

        bool const is_symmetric_around_origin = std::abs(interval_start + interval_end) < 1e-18;
        bool const half_length_is_pi = std::abs(interval_end - dealii::numbers::PI) < 1e-18;

        AssertThrow(is_symmetric_around_origin && half_length_is_pi,
                    dealii::ExcMessage(
                      "Solution is only periodic on [-pi, pi]^2 domain (ignoring multiples)."));

        create_periodic_box(tria,
                            0 /* n_refine_space */,
                            periodic_face_pairs,
                            1 /* repetitions */,
                            interval_start,
                            interval_end);
      }
      else
      {
        if(element_type == ElementType::Hypercube)
        {
          dealii::GridGenerator::hyper_cube(tria, interval_start, interval_end, true);
        }
        else
        {
          dealii::Point<dim> p1, p2;
          for(unsigned int d = 0; d < dim; ++d)
          {
            p1[d] = interval_start;
            p2[d] = interval_end;
          }
          // four layers in the last direction contain all types of cells in 3d
          std::vector<unsigned int> repetitions(dim, 2);
          if(element_type == ElementType::Mixed and dim == 3)
            repetitions[dim - 1] = 4;
          create_subdivided_hyper_rectangle(
            tria, repetitions, p1, p2, element_type, true /* colorize */);
        }
      }

      // Save the *coarse* triangulation for later deserialization.
      if(write_restart and this->param.grid.triangulation_type == TriangulationType::Serial)
      {
        save_coarse_triangulation<dim>(this->param.restart_data, tria);
      }

      if(global_refinements > 0)
        tria.refine_global(global_refinements);
    };

    GridUtilities::create_triangulation_with_multigrid<dim>(grid,
                                                            this->mpi_comm,
                                                            this->param.grid,
                                                            this->param.involves_h_multigrid(),
                                                            lambda_create_triangulation,
                                                            {} /* no local refinements */);

    // mappings
    GridUtilities::create_mapping_with_multigrid(mapping,
                                                 multigrid_mappings,
                                                 this->param.grid.element_type,
                                                 this->param.mapping_degree,
                                                 this->param.mapping_degree_coarse_grids,
                                                 this->param.involves_h_multigrid());
  }

  std::shared_ptr<dealii::Function<dim>>
  create_mesh_movement_function() final
  {
    std::shared_ptr<dealii::Function<dim>> mesh_motion;

    if(move_grid)
    {
      MeshMovementData<dim> data;
      data.temporal = MeshMovementAdvanceInTime::Sin;
      data.shape    = MeshMovementShape::Sin;
      for(unsigned int d = 0; d < dim; ++d)
        data.dimensions[d] = std::abs(interval_end - interval_start);
      data.amplitude = std::abs(interval_end - interval_start) / 15.0;
      // time period chosen independently to avoid large convective ALE velocities
      data.period                         = 0.4;
      data.t_start                        = start_time;
      data.t_end                          = end_time;
      data.spatial_number_of_oscillations = 1.0;
      mesh_motion.reset(new CubeMeshMovementFunctions<dim>(data));
    }
    return mesh_motion;
  }

  void
  set_boundary_descriptor() final
  {
    if(boundary_condition == BoundaryCondition::Periodic)
    {
      // periodic boundary conditions are handled in `create_grid()`.
      AssertThrow(move_grid == false,
                  dealii::ExcMessage("Mesh movement contradicts periodic boundary conditions."));
    }
    else
    {
      typedef typename std::pair<dealii::types::boundary_id, std::shared_ptr<dealii::Function<dim>>>
        pair;

      for(unsigned int i = 0; i < 2 * dim; ++i)
      {
        if((i == 0 and (boundary_condition == BoundaryCondition::MixedDirichletNeumann)) or
           boundary_condition == BoundaryCondition::PureNeumann)
        {
          // Neumann boundary condition for pure Neumann problem or on boundary with id 0 for the
          // mixed problem.
          this->boundary_descriptor->velocity->neumann_bc.insert(
            pair(i, new NeumannBoundaryVelocity<dim>(this->param.formulation_viscous_term)));

          this->boundary_descriptor->pressure->dirichlet_bc.insert(
            pair(i, new AnalyticalSolutionPressure<dim>()));
        }
        else
        {
          // Dirichlet boundary conditions.
          this->boundary_descriptor->velocity->dirichlet_bc.insert(
            pair(i, new AnalyticalSolutionVelocity<dim>()));
          this->boundary_descriptor->pressure->neumann_bc.insert(i);
        }
      }
    }
  }

  void
  set_field_functions() final
  {
    this->field_functions->initial_solution_velocity.reset(new AnalyticalSolutionVelocity<dim>());
    this->field_functions->initial_solution_pressure.reset(new AnalyticalSolutionPressure<dim>());
    this->field_functions->analytical_solution_pressure.reset(
      new AnalyticalSolutionPressure<dim>());
    this->field_functions->analytical_solution_velocity.reset(
      new AnalyticalSolutionVelocity<dim>());
    this->field_functions->right_hand_side.reset(new RightHandSide<dim>(
      include_convective_term, kinematic_viscosity, generalized_newtonian_model_data));
  }

  std::shared_ptr<PostProcessorBase<dim, Number>>
  create_postprocessor() final
  {
    PostProcessorData<dim> pp_data;

    // write output for visualization of results
    pp_data.output_data.time_control_data.is_active        = this->output_parameters.write;
    pp_data.output_data.time_control_data.start_time       = start_time;
    pp_data.output_data.time_control_data.trigger_interval = (end_time - start_time) / 100.0;
    pp_data.output_data.directory        = this->output_parameters.directory + "vtu/";
    pp_data.output_data.filename         = this->output_parameters.filename;
    pp_data.output_data.write_divergence = true;
    pp_data.output_data.write_shear_rate = true;
    pp_data.output_data.write_viscosity  = true;
    pp_data.output_data.degree           = this->param.degree_u;
    // Higher-order output is not available for 3D simplices and mixed meshes.
    pp_data.output_data.write_higher_order = not(
      (element_type == ElementType::Simplex and dim == 3) or element_type == ElementType::Mixed);

    // calculation of velocity error
    pp_data.error_data_u.compute_convergence_table          = compute_convergence_table;
    pp_data.error_data_u.write_errors_to_file               = true;
    pp_data.error_data_u.time_control_data.is_active        = true;
    pp_data.error_data_u.time_control_data.start_time       = start_time;
    pp_data.error_data_u.time_control_data.trigger_interval = (end_time - start_time);
    pp_data.error_data_u.analytical_solution.reset(new AnalyticalSolutionVelocity<dim>());
    pp_data.error_data_u.calculate_relative_errors = true; // false;
    pp_data.error_data_u.name                      = "velocity";
    pp_data.error_data_u.directory                 = this->output_parameters.directory;

    // ... pressure error
    pp_data.error_data_p.write_errors_to_file               = true;
    pp_data.error_data_p.time_control_data.is_active        = true;
    pp_data.error_data_p.time_control_data.start_time       = start_time;
    pp_data.error_data_p.time_control_data.trigger_interval = (end_time - start_time);
    pp_data.error_data_p.analytical_solution.reset(new AnalyticalSolutionPressure<dim>());
    pp_data.error_data_p.calculate_relative_errors = true; // false;
    pp_data.error_data_p.name                      = "pressure";
    pp_data.error_data_p.directory                 = this->output_parameters.directory;

    std::shared_ptr<PostProcessorBase<dim, Number>> pp;
    pp.reset(new PostProcessorManufactured<dim, Number>(
      pp_data, this->mpi_comm, calculate_mass_conservation, end_time));

    return pp;
  }

  bool read_restart  = false;
  bool write_restart = false;
  bool move_grid     = false;

  bool restart_identical_discretization = false;

  InverseMassType               inverse_mass_type             = InverseMassType::MatrixfreeOperator;
  bool                          multigrid_coarse_grid_amg     = false;
  SchurComplementPreconditioner preconditioner_pressure_block = SchurComplementPreconditioner::None;

  bool            apply_leray_projection                            = true;
  DivergenceErrorCorrection       divergence_error_correction   = DivergenceErrorCorrection::Automatic;
  bool            rotational_formulation                            = true;
  bool            use_divergence_penalty_hdiv                       = false;
  bool            penalty_terms_in_separate_step                    = false;
  bool            incremental_penalty_step                          = true;
  double          divergence_penalty_factor                         = 1.0;
  bool            multigrid_projection                              = false;
  unsigned int    update_preconditioner_projection_every_time_steps = 1;
  VertexPatchData patch_data_projection;
  bool            calculate_mass_conservation = false;

  ElementType           element_type           = ElementType::Hypercube;
  TriangulationType     triangulation_type     = TriangulationType::Distributed;
  SpatialDiscretization spatial_discretization = SpatialDiscretization::L2;
  DegreePressure        degree_pressure        = DegreePressure::MixedOrder;

  bool                         include_convective_term = true;
  BoundaryCondition            boundary_condition      = BoundaryCondition::PureDirichlet;
  double                       start_time              = 0.0;
  double                       end_time                = 0.1;
  double                       density                 = 1000.0;
  double                       kinematic_viscosity     = 5e-6;
  TurbulenceEddyViscosityModel turbulence_model        = TurbulenceEddyViscosityModel::Undefined;

  // time step size, values <= 0 use (end_time - start_time) / 20
  double       time_step_size        = -1.0;
  unsigned int order_time_integrator = 2;

  // compute a convergence table from the error files of all runs (`run_<id>_*`)
  // in the output directory, which hence has to be empty before the first run
  bool compute_convergence_table = false;

  FormulationViscousTerm formulation_viscous_term = FormulationViscousTerm::DivergenceFormulation;
  TemporalDiscretization temporal_discretization  = TemporalDiscretization::Undefined;
  TreatmentOfConvectiveTerm treatment_of_convective_term =
    TreatmentOfConvectiveTerm::LinearlyImplicit;
  TreatmentOfVariableViscosity treatment_of_variable_viscosity =
    TreatmentOfVariableViscosity::Explicit;

  // initial guesses of the solvers and reference of the relative tolerances of
  // the linear solvers
  InitialGuessType initial_guess_type_pressure_poisson = InitialGuessType::Extrapolation;
  InitialGuessType initial_guess_type_momentum         = InitialGuessType::Extrapolation;
  InitialGuessType initial_guess_type_coupled          = InitialGuessType::Extrapolation;
  RelTolReference  rel_tol_reference                   = RelTolReference::InitialResidual;

  // projection initial guess: number of previous solutions used, relative
  // tolerance for dropping linearly dependent ones and storing the products
  unsigned int n_vectors_projection_pressure_poisson      = 6;
  unsigned int n_vectors_projection_momentum              = 6;
  double       eps_projection_pressure_poisson            = 1e-6;
  double       eps_projection_momentum                    = 1e-6;
  bool         store_products_projection_pressure_poisson = false;
  bool         store_products_projection_momentum         = false;

  GeneralizedNewtonianModelData generalized_newtonian_model_data;
  double                        interval_start = 0.0;
  double                        interval_end   = 0.1;
};

} // namespace IncNS

} // namespace ExaDG

#include <exadg/incompressible_navier_stokes/user_interface/implement_get_application.h>

#endif /* APPLICATIONS_INCOMPRESSIBLE_NAVIER_STOKES_NAVIER_STOKES_MANUFACTURED_APPLICATION_H_ */
