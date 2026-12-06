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
#include <iomanip>
#include <limits>
#include <memory>

// deal.II
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_tools.h>
#include <deal.II/grid/manifold_lib.h>

// ExaDG
#include <exadg/incompressible_navier_stokes/postprocessor/postprocessor.h>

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
template<int dim>
class ContractionManifold : public dealii::ChartManifold<dim, dim>
{
public:
  ContractionManifold(double const r_in_in,
                      double const r_out_in,
                      double const x_center_in,
                      double const width_in)
    : r_in(r_in_in), r_out(r_out_in), x_center(x_center_in), width(width_in)
  {
  }

  double
  radius(double const x) const
  {
    return r_out + 0.5 * (r_in - r_out) * (1.0 - std::tanh((x - x_center) / width));
  }

  dealii::Point<dim>
  pull_back(dealii::Point<dim> const & space_point) const override
  {
    double const       r = radius(space_point[0]);
    dealii::Point<dim> chart_point;
    chart_point[0] = space_point[0];
    for(unsigned int d = 1; d < dim; ++d)
      chart_point[d] = space_point[d] / r;
    return chart_point;
  }

  dealii::Point<dim>
  push_forward(dealii::Point<dim> const & chart_point) const override
  {
    double const       r = radius(chart_point[0]);
    dealii::Point<dim> space_point;
    space_point[0] = chart_point[0];
    for(unsigned int d = 1; d < dim; ++d)
      space_point[d] = chart_point[d] * r;
    return space_point;
  }

  std::unique_ptr<dealii::Manifold<dim>>
  clone() const override
  {
    return std::make_unique<ContractionManifold<dim>>(r_in, r_out, x_center, width);
  }

private:
  double const r_in;
  double const r_out;
  double const x_center;
  double const width;
};

template<int dim>
class InflowVelocityBC : public dealii::Function<dim>
{
public:
  InflowVelocityBC(double const u_max_in, double const r_in_at_inlet_in, double const ramp_time_in)
    : dealii::Function<dim>(dim, 0.0),
      u_max(u_max_in),
      r_in_at_inlet(r_in_at_inlet_in),
      ramp_time(ramp_time_in)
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
    double       scale   = 1.0;
    if(ramp_time > 0.0)
    {
      double const t = this->get_time();
      if(t < ramp_time)
        scale = 0.5 * (1.0 - std::cos(dealii::numbers::PI * t / ramp_time));
    }
    return u_max * scale * profile;
  }

private:
  double const u_max;
  double const r_in_at_inlet;
  double const ramp_time;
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

  PostProcessorPolymer(PostProcessorData<dim> const & postprocessor_data,
                       MPI_Comm const &               mpi_comm_in,
                       double const                   nu_inf_in,
                       double const                   nu_margin_in,
                       double const                   kappa_in,
                       double const                   lambda_in,
                       double const                   a_in,
                       double const                   n_in,
                       bool const                     use_gnn_in,
                       double const                   end_time_in,
                       bool const                     steady_in)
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

    bool const is_final = steady or (time >= end_time - 1e-12);
    if(not is_final or op_ptr == nullptr)
      return;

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
    double nu_min_local   = std::numeric_limits<double>::max();
    double nu_max_local   = 0.0;
    double gdot_max_local = 0.0;

    std::vector<dealii::Tensor<2, dim>> grad_u(quad_cell.size());
    std::vector<dealii::Tensor<1, dim>> val_u_face(quad_face.size());
    std::vector<Number>                 val_p_face(quad_face.size());

    auto cell_p = dof_p.begin_active();
    for(auto const & cell_u : dof_u.active_cell_iterators())
    {
      if(cell_u->is_locally_owned())
      {
        fe_val_u.reinit(cell_u);
        fe_val_u[vel_extractor].get_function_gradients(vel_ghosted, grad_u);

        for(unsigned int q = 0; q < quad_cell.size(); ++q)
        {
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
    double const nu_min   = dealii::Utilities::MPI::min(nu_min_local, this->mpi_comm);
    double const nu_max   = dealii::Utilities::MPI::max(nu_max_local, this->mpi_comm);
    double const gdot_max = dealii::Utilities::MPI::max(gdot_max_local, this->mpi_comm);

    double const mass_err_rel =
      (std::abs(q_in) > 0.0) ? std::abs(q_in + q_out) / std::abs(q_in) : 0.0;
    double const p_in_avg = (area_in > 0.0) ? p_in_int / area_in : 0.0;
    double const nu_ratio = (nu_min > 0.0) ? nu_max / nu_min : 1.0;

    pcout << std::endl
          << "Polymer contraction diagnostics (t = " << std::scientific << std::setprecision(4)
          << time << "):" << std::endl
          << "  Flow rate inlet  (Q_in):      " << q_in << std::endl
          << "  Flow rate outlet (Q_out):     " << q_out << std::endl
          << "  Relative mass error:          " << mass_err_rel << std::endl
          << "  Mean inlet pressure (dp):     " << p_in_avg << std::endl
          << "  Broken ||div u||_L2:          " << div_l2 << std::endl
          << "  Max shear rate (gdot_max):    " << gdot_max << std::endl
          << "  Realized viscosity min:       " << nu_min << std::endl
          << "  Realized viscosity max:       " << nu_max << std::endl
          << "  Realized viscosity contrast:  " << nu_ratio << std::endl;
  }

private:
  double const               nu_inf;
  double const               nu_margin;
  double const               kappa;
  double const               lambda;
  double const               a_param;
  double const               n_param;
  bool const                 use_gnn;
  double const               end_time;
  bool const                 steady;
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

      // Geometry: smooth 4:1 axisymmetric curved contraction die
      prm.add_parameter("RadiusIn", radius_in, "Upstream reservoir radius.", dealii::Patterns::Double(1e-6, 1e6), false);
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
      prm.add_parameter("AbsTol", abs_tol, "Linear solver absolute tolerance.", dealii::Patterns::Double(0.0, 1.0), false);
      prm.add_parameter("RelTol", rel_tol, "Linear solver relative tolerance.", dealii::Patterns::Double(0.0, 1.0), false);
      prm.add_parameter("AbsTolNewton", abs_tol_newton, "Newton absolute tolerance.", dealii::Patterns::Double(0.0, 1.0), false);
      prm.add_parameter("RelTolNewton", rel_tol_newton, "Newton relative tolerance.", dealii::Patterns::Double(0.0, 1.0), false);
      prm.add_parameter("MaxIterLinear", max_iter_linear, "Max linear solver iterations.", dealii::Patterns::Integer(1, 10000), false);
      prm.add_parameter("MaxIterNewton", max_iter_newton, "Max Newton iterations.", dealii::Patterns::Integer(1, 500), false);
      prm.add_parameter("GradDivCoefficient", grad_div_coefficient, "Grad-div / AL coefficient gamma.", dealii::Patterns::Double(0.0, 1e12), false);
      prm.add_parameter("GradDivFormulation", grad_div_formulation, "Grad-div formulation.");
      prm.add_parameter("GradDivWeighting", grad_div_weighting, "Grad-div weighting (Constant or Viscosity).");
      prm.add_parameter("PenaltyTermsInVelocityPreconditioner", penalty_terms_in_velocity_preconditioner, "Include div/conti penalties in velocity MG.", dealii::Patterns::Bool(), false);
      prm.add_parameter("PreconditionerPressureBlock", preconditioner_pressure_block, "Pressure Schur preconditioner.");
      prm.add_parameter("MultigridTypeVelocityBlock", multigrid_type_velocity_block, "Velocity MG type (pMG, phMG, etc.).");
      prm.add_parameter("MultigridCoarseSolverVelocityBlock", multigrid_coarse_solver_velocity_block, "Velocity MG coarse solver.");
      prm.add_parameter("MultigridCoarseDirectSolverVelocityBlock", multigrid_coarse_direct_solver_velocity_block, "Direct coarse backend (AmesosKLU, PETScMUMPS, PETScMUMPSBLR).");
      prm.add_parameter("SmootherVelocityBlock", smoother_velocity_block, "Velocity MG smoother.");
      prm.add_parameter("SmootherPreconditionerVelocityBlock", smoother_preconditioner_velocity_block, "Velocity MG smoother preconditioner.");
      prm.add_parameter("SmootherIterationsVelocityBlock", smoother_iterations_velocity_block, "Velocity MG smoother iterations.", dealii::Patterns::Integer(1, 50), false);
      prm.add_parameter("PatchSolver", patch_data.solver, "Vertex patch solver.");
      prm.add_parameter("PatchCombination", patch_data.combination, "Vertex patch combination.");
      prm.add_parameter("PatchWoodburyInnerIterations", patch_data.woodbury_inner_iterations, "Inner GMRES iterations for Woodbury.", dealii::Patterns::Integer(0, 50), false);
      prm.add_parameter("PatchPrintTimings", patch_data.print_timings, "Print Woodbury/Schwarz timing breakdown.", dealii::Patterns::Bool(), false);
      prm.add_parameter("PrintNewtonIterations", print_newton_iterations, "Print per-iteration Newton diagnostics.", dealii::Patterns::Bool(), false);
      prm.add_parameter("UpdatePreconditionerEveryNewtonIterations", update_prec_newton, "Update coupled preconditioner every N Newton iters (0 = disable periodic).", dealii::Patterns::Integer(0, 1000), false);
      prm.add_parameter("UpdatePreconditionerKrylovGrowthFactor", update_prec_krylov_factor, "Rebuild coupled preconditioner if Krylov iters grow by this factor (>0).", dealii::Patterns::Double(0.0, 100.0), false);
      prm.add_parameter("UpdatePreconditionerEveryTimeSteps", update_prec_ts, "Update coupled preconditioner every N time steps.", dealii::Patterns::Integer(1, 1000), false);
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

    // TEMPORAL DISCRETIZATION
    this->param.solver_type =
      (problem_type == ProblemType::Steady) ? SolverType::Steady : SolverType::Unsteady;
    this->param.temporal_discretization              = temporal_discretization;
    this->param.treatment_of_convective_term         = treatment_of_convective_term;
    this->param.order_time_integrator                = order_time_integrator;
    this->param.start_with_low_order                 = true;
    this->param.calculation_of_time_step_size        = TimeStepCalculation::UserSpecified;
    this->param.adaptive_time_stepping               = false;
    this->param.time_step_size                       = time_step_size;
    this->param.solver_info_data.interval_time_steps = 1;

    // SPATIAL DISCRETIZATION
    this->param.grid.element_type                 = ElementType::Simplex;
    this->param.grid.triangulation_type           = TriangulationType::FullyDistributed;
    this->param.grid.create_coarse_triangulations = true;
    this->param.mapping_degree                    = mapping_degree;
    this->param.mapping_degree_coarse_grids       = mapping_degree_coarse_grids;
    this->param.degree_p                          = DegreePressure::MixedOrder;

    // Penalty terms
    this->param.use_divergence_penalty               = true;
    this->param.divergence_penalty_factor            = 1.0;
    this->param.use_continuity_penalty               = true;
    this->param.continuity_penalty_factor            = 1.0;
    this->param.continuity_penalty_components        = ContinuityPenaltyComponents::Normal;
    this->param.continuity_penalty_use_boundary_data = true;
    this->param.apply_penalty_terms_in_postprocessing_step =
      (this->param.solver_type == SolverType::Unsteady and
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
    this->param.preconditioner_projection        = PreconditionerProjection::InverseMassMatrix;
    this->param.update_preconditioner_projection = false;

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
      PreconditionerSmoother::PointJacobi;
    this->param.multigrid_data_momentum.coarse_problem.solver =
      this->param.non_explicit_convective_problem() ? MultigridCoarseGridSolver::GMRES :
                                                      MultigridCoarseGridSolver::CG;
    this->param.multigrid_data_momentum.coarse_problem.preconditioner =
      MultigridCoarseGridPreconditioner::AMG;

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

    this->param.preconditioner_pressure_block                       = preconditioner_pressure_block;
    this->param.multigrid_data_pressure_block.type                  = MultigridType::cphMG;
    this->param.multigrid_data_pressure_block.coarse_problem.solver = MultigridCoarseGridSolver::CG;
    this->param.multigrid_data_pressure_block.coarse_problem.preconditioner =
      MultigridCoarseGridPreconditioner::AMG;
    this->param.iterative_solve_of_pressure_block = false;

    this->param.grad_div_coefficient    = grad_div_coefficient;
    this->param.grad_div_penalty_factor = 1.0;
    this->param.grad_div_formulation    = grad_div_formulation;
    this->param.grad_div_weighting      = grad_div_weighting;
  }

  void
  create_grid(Grid<dim> &                                       grid,
              std::shared_ptr<dealii::Mapping<dim>> &           mapping,
              std::shared_ptr<MultigridMappings<dim, Number>> & multigrid_mappings) final
  {
    ContractionManifold<dim> const contraction_manifold(radius_in,
                                                        radius_out,
                                                        0.0 /* x_center */,
                                                        transition_width);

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

    // Map every level (fine + coarse_triangulations) into the smooth 4:1 curved
    // contraction die and attach ContractionManifold identically on all levels.
    // Move vertices directly via cell_iterators() rather than GridTools::transform()
    // so multi-level FullyDistributed simplex meshes with artificial cells work cleanly.
    auto map_and_attach_manifold = [&](dealii::Triangulation<dim> & tria) {
      tria.set_all_manifold_ids(0);
      tria.set_manifold(0, contraction_manifold);
      std::vector<bool> vertex_touched(tria.n_vertices(), false);
      for(auto const & cell : tria.cell_iterators())
      {
        for(unsigned int const v : cell->vertex_indices())
        {
          unsigned int const vid = cell->vertex_index(v);
          if(not vertex_touched[vid])
          {
            cell->vertex(v)     = contraction_manifold.push_forward(cell->vertex(v));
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
    ContractionManifold<dim> const contraction_manifold(radius_in,
                                                        radius_out,
                                                        0.0,
                                                        transition_width);
    double const                   r_at_inlet = contraction_manifold.radius(-half_length);

    typedef typename std::pair<dealii::types::boundary_id, std::shared_ptr<dealii::Function<dim>>>
      pair;

    // 0: no-slip curved contraction die wall
    this->boundary_descriptor->velocity->dirichlet_bc.insert(
      pair(0, new dealii::Functions::ZeroFunction<dim>(dim)));
    this->boundary_descriptor->pressure->neumann_bc.insert(0);

    // 1: parabolic inflow at x = -half_length
    this->boundary_descriptor->velocity->dirichlet_bc.insert(
      pair(1, new InflowVelocityBC<dim>(inlet_max_velocity, r_at_inlet, ramp_time)));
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
    pp_data.output_data.time_control_data.is_active = this->output_parameters.write;
    pp_data.output_data.directory                   = this->output_parameters.directory;
    pp_data.output_data.filename                    = this->output_parameters.filename;
    pp_data.output_data.write_viscosity             = true;
    pp_data.output_data.write_shear_rate            = true;
    pp_data.output_data.degree                      = this->param.degree_u;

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
                                                               problem_type == ProblemType::Steady);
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

  double             grad_div_coefficient = 10.0;
  GradDivFormulation grad_div_formulation = GradDivFormulation::AugmentationExactPreconditioner;
  GradDivWeighting   grad_div_weighting   = GradDivWeighting::Viscosity;
  bool               penalty_terms_in_velocity_preconditioner = true;
  SchurComplementPreconditioner preconditioner_pressure_block =
    SchurComplementPreconditioner::CahouetChabard;
  MultigridType             multigrid_type_velocity_block = MultigridType::phMG;
  MultigridCoarseGridSolver multigrid_coarse_solver_velocity_block =
    MultigridCoarseGridSolver::Direct;
  MultigridCoarseGridDirectSolver multigrid_coarse_direct_solver_velocity_block =
    MultigridCoarseGridDirectSolver::PETScMUMPS;
  MultigridSmoother      smoother_velocity_block = MultigridSmoother::GMRES;
  PreconditionerSmoother smoother_preconditioner_velocity_block =
    PreconditionerSmoother::VertexPatch;
  unsigned int    smoother_iterations_velocity_block = 2;
  VertexPatchData patch_data;
  bool            print_newton_iterations   = false;
  unsigned int    update_prec_newton        = 5;
  double          update_prec_krylov_factor = 0.0;
  unsigned int    update_prec_ts            = 1;
};

} // namespace IncNS
} // namespace ExaDG

#include <exadg/incompressible_navier_stokes/user_interface/implement_get_application.h>

#endif /* APPLICATIONS_INCOMPRESSIBLE_NAVIER_STOKES_POLYMER_CONTRACTION_APPLICATION_H_ */
