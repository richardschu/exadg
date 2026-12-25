/*  ______________________________________________________________________
 *
 *  ExaDG - High-Order Discontinuous Galerkin for the Exa-Scale
 *
 *  Copyright (C) 2021 by the ExaDG authors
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

#ifndef APPLICATIONS_STRUCTURE_BAR_APPLICATION_H_
#define APPLICATIONS_STRUCTURE_BAR_APPLICATION_H_

#include <exadg/grid/deformed_cube_manifold.h>
#include <exadg/solvers_and_preconditioners/nonlinear_solvers/fixed_point_solver.h>
#include <exadg/utilities/general_parameters.h>

namespace ExaDG
{
namespace Structure
{
template<int dim>
class DisplacementDBC : public dealii::Function<dim>
{
public:
  DisplacementDBC(double const displacement,
                  bool const   load_ramping,
                  bool const   unsteady,
                  bool const   is_displacement_else_acceleration,
                  double const end_time)
    : dealii::Function<dim>(dim),
      displacement(displacement),
      load_ramping(load_ramping),
      unsteady(unsteady),
      is_displacement_else_acceleration(is_displacement_else_acceleration),
      end_time(end_time)
  {
  }

  double
  value(dealii::Point<dim> const & point, unsigned int const component) const final
  {
    (void)point;

    double factor = load_ramping ? this->get_time() : 1.0;

    if(unsteady)
    {
      if(is_displacement_else_acceleration)
      {
        factor = std::pow(std::sin(this->get_time() * 2.0 * dealii::numbers::PI / end_time), 2.0);
      }
      else
      {
        factor =
          2 * std::pow(2.0 * dealii::numbers::PI / end_time, 2.0) *
          (1.0 -
           2.0 * std::pow(std::sin(this->get_time() * 2.0 * dealii::numbers::PI / end_time), 2.0));
      }
    }

    if(component == 0)
      return displacement * factor;
    else
      return 0.0;
  }

private:
  double const displacement;
  bool const   load_ramping;
  bool const   unsteady;
  bool const   is_displacement_else_acceleration;
  double const end_time;
};

template<int dim>
class VolumeForce : public dealii::Function<dim>
{
public:
  VolumeForce(double volume_force, bool load_ramping)
    : dealii::Function<dim>(dim), volume_force(volume_force), load_ramping(load_ramping)
  {
  }

  double
  value(dealii::Point<dim> const & point, unsigned int const component) const final
  {
    (void)point;

    double factor = load_ramping ? this->get_time() : 1.0;

    if(component == 0)
      return volume_force * factor; // volume force in x-direction
    else
      return 0.0;
  }

private:
  double const volume_force;
  bool const   load_ramping;
};

template<int dim>
class AreaForce : public dealii::Function<dim>
{
public:
  AreaForce(double areaforce, bool const load_ramping)
    : dealii::Function<dim>(dim), areaforce(areaforce), load_ramping(load_ramping)
  {
  }

  double
  value(dealii::Point<dim> const & point, unsigned int const component) const final
  {
    (void)point;

    double factor = load_ramping ? this->get_time() : 1.0;

    if(component == 0)
      return areaforce * factor; // area force  in x-direction
    else
      return 0.0;
  }

private:
  double const areaforce;
  bool const   load_ramping;
};

// Analytical solution of linear elasticity for a uniaxial stress state: the bar is free to contract
// in lateral direction (plane stress for dim == 2).
template<int dim>
class SolutionUniaxialStress : public dealii::Function<dim>
{
public:
  SolutionUniaxialStress(double const axial_strain, double const poisson_ratio)
    : dealii::Function<dim>(dim), axial_strain(axial_strain), poisson_ratio(poisson_ratio)
  {
  }

  double
  value(dealii::Point<dim> const & p, unsigned int const c) const final
  {
    return (c == 0 ? axial_strain : -poisson_ratio * axial_strain) * p[c];
  }

private:
  double const axial_strain;
  double const poisson_ratio;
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
    {            
      prm.add_parameter("Length",                   length,                                     "Length of domain.");
      prm.add_parameter("Height",                   height,                                     "Height of domain.");
      prm.add_parameter("Width",                    width,                                      "Width of domain.");
      prm.add_parameter("UseVolumeForce",           use_volume_force,                           "Use volume force.");
      prm.add_parameter("SpatialIntegration",       spatial_integration,                        "Use spatial integration.");
      prm.add_parameter("ForceMaterialResidual",    force_material_residual,                    "Use undeformed configuration to evaluate the residual.");
      prm.add_parameter("StableFormulation",        stable_formulation,                         "Use a stable formulation.");
      prm.add_parameter("LoadIncrement",            load_increment,                             "Load increment used in QuasiStatic solver.");
      prm.add_parameter("CacheLevel",               cache_level,                                "Data stored in the integration points.");
      prm.add_parameter("InvalidJacobianTreatment", invalid_jacobian_treatment,                 "Treatment of inadmissible deformation states with J <= JacobianTolerance.");
      prm.add_parameter("JacobianTolerance",        jacobian_tolerance,                         "Lower bound on J = det(F) for admissible deformation states.", dealii::Patterns::Double(1.0e-12, 0.9999), false);
      prm.add_parameter("MultigridLevelInvalidJacobianTreatment", multigrid_level_invalid_jacobian_treatment, "Treatment of inadmissible deformation states on MG levels.");
      prm.add_parameter("MultigridCoarseLevelMinJacobian", multigrid_coarse_level_min_jacobian, "Min. J on coarse MG levels for finite strains (0 = off).", dealii::Patterns::Double(0.0, 0.9999), false);
      prm.add_parameter("PrintSolverInfo",          print_solver_info,                          "Print Newton and MG level linearization info.", dealii::Patterns::Bool(), false);
      prm.add_parameter("MappingStrength",          mapping_strength,                           "Strength of the mapping applied.");
      prm.add_parameter("VolumeForce",              volume_force,                               "Volume force.");
      prm.add_parameter("BoundaryType",             boundary_type,                              "Type of boundary condition, Dirichlet vs Neumann.");
      prm.add_parameter("ProblemType",              problem_type,                               "Problem type considered, QuasiStatic vs Unsteady vs. Steady");
      prm.add_parameter("MaterialType",             material_type,                              "StVenantKirchhoff vs. IncompressibleNeoHookean");
      prm.add_parameter("WeakDamping",              weak_damping_coefficient,                   "Weak damping coefficient for unsteady problems.");
      prm.add_parameter("Displacement",             displacement,                               "Displacement of right boundary in case of Dirichlet BC.");
      prm.add_parameter("Traction",                 area_force,                                 "Traction acting on right boundary in case of Neumann BC.");
      prm.add_parameter("LargeDeformation",         large_deformation,                          "Consider finite strains or linear elasticity.");
      prm.add_parameter("Preconditioner",           preconditioner,                             "None, PointJacobi, AMG, AdditiveSchwarz or Multigrid");
      prm.add_parameter("SpringCoefficient",        spring_coefficient,                         "Exterior spring stiffness.");
      prm.add_parameter("DashpotCoefficient",       dashpot_coefficient,                        "Exterior daspot coefficient.");
      prm.add_parameter("ExteriorPressure",         exterior_pressure,                          "Exterior pressure.");
      prm.add_parameter("PullBackTraction",         pull_back_traction,                         "Traction and exterior pressure act on the deformed surface (follower load).");
      prm.add_parameter("InvAnalAccelMethRamp",     inverse_analysis_acceleration_method_ramp,  "Acceleration method for inverse analysis (ramp phase).");
      prm.add_parameter("InvAnalAccelMethFinal",    inverse_analysis_acceleration_method_final, "Acceleration method for inverse analysis (final phase).");
      prm.add_parameter("InvAnalExtrapolation",     inverse_analysis_extrapolation,             "Extrapolate the iterate in the ramp phase of the inverse analysis.", dealii::Patterns::Bool(), false);
      prm.add_parameter("InvAnalSpringsAtTarget",   inverse_analysis_springs_at_target,         "Robin springs at rest in the configuration of the inverse analysis.", dealii::Patterns::Bool(), false);
      prm.add_parameter("AdaptiveRefinement",       adaptive_refinement,                        "Static adaptive refinement of the mesh.");
      prm.add_parameter("UseMatrixBasedOperator",   use_matrix_based_operator,                  "Use matrix-based operators in global Krylov solver and Multigrid.");
      prm.add_parameter("MinDegreeMatrixFree",      min_degree_matrix_free,                     "Minimum polynomial degree for matrix-free operators in multigrid.");
    }
    prm.leave_subsection();
    // clang-format on
  }

private:
  void
  set_parameters() final
  {
    this->param.problem_type      = problem_type;
    this->param.body_force        = use_volume_force;
    this->param.large_deformation = large_deformation;
    // The inverse problem needs the pull-back of the loading in case it immediately converges.
    this->param.pull_back_body_force = problem_type == ProblemType::InverseAnalysis;
    this->param.pull_back_traction =
      problem_type == ProblemType::InverseAnalysis or pull_back_traction;
    this->param.spatial_integration        = spatial_integration;
    this->param.cache_level                = cache_level;
    this->param.invalid_jacobian_treatment = invalid_jacobian_treatment;
    this->param.jacobian_tolerance         = jacobian_tolerance;
    this->param.force_material_residual    = force_material_residual;
    this->param.stable_formulation         = stable_formulation;

    this->param.density = density;
    if(this->param.problem_type == ProblemType::Unsteady and weak_damping_coefficient > 0.0)
    {
      this->param.weak_damping_active      = true;
      this->param.weak_damping_coefficient = weak_damping_coefficient;
    }

    this->param.start_time      = start_time;
    this->param.end_time        = end_time;
    this->param.time_step_size  = end_time / 200.;
    this->param.gen_alpha_type  = GenAlphaType::BossakAlpha;
    this->param.spectral_radius = 0.8;
    this->param.solver_info_data.interval_time_steps =
      problem_type == ProblemType::Unsteady ? 200 : 2;

    this->param.mapping_degree              = this->param.degree;
    this->param.mapping_degree_coarse_grids = this->param.degree;

    this->param.grid.element_type = ElementType::Hypercube; // Simplex;
    if(this->param.grid.element_type == ElementType::Simplex)
    {
      this->param.grid.triangulation_type           = TriangulationType::FullyDistributed;
      this->param.grid.create_coarse_triangulations = true;
    }
    else if(this->param.grid.element_type == ElementType::Hypercube)
    {
      this->param.grid.triangulation_type = TriangulationType::Distributed;
      this->param.grid.create_coarse_triangulations =
        adaptive_refinement ? true : false; // required for adaptive refinement
    }

    this->param.load_increment = load_increment;
    this->param.use_extrapolation_continuation =
      problem_type == ProblemType::InverseAnalysis ? inverse_analysis_extrapolation : true;

    this->param.inverse_analysis_use_separate_ramp_solver = true;
    // A failed evaluation rejects the last step in `Armijo`/`ArmijoAitken`,
    // hence few retries with reduced load increments are sufficient.
    this->param.inverse_analysis_max_retries_per_step    = 2;
    this->param.inverse_analysis_robin_springs_at_target = inverse_analysis_springs_at_target;
    this->param.inverse_analysis_acceleration_method_ramp =
      inverse_analysis_acceleration_method_ramp;
    this->param.inverse_analysis_acceleration_method_final =
      inverse_analysis_acceleration_method_final;

    this->param.inverse_analysis_solver_parameters.abs_tol           = 1.0e-16;
    this->param.inverse_analysis_solver_parameters.rel_tol           = 1.0e-9;
    this->param.inverse_analysis_solver_parameters.omega_init        = 0.3;
    this->param.inverse_analysis_solver_parameters.reused_time_steps = 0;
    this->param.inverse_analysis_solver_parameters.max_iter          = 200;
    this->param.inverse_analysis_solver_parameters.delay_acceleration =
      this->param.inverse_analysis_use_separate_ramp_solver ?
        0 :
        static_cast<unsigned int>(1.0 / load_increment);
    this->param.inverse_analysis_solver_parameters.drop_tol_QR = 1.0e-2;

    this->param.use_matrix_based_operator             = use_matrix_based_operator;
    this->param.sparse_matrix_type                    = SparseMatrixType::Trilinos;
    this->param.multigrid_data.min_degree_matrix_free = min_degree_matrix_free;

    this->param.newton_solver_data                  = Newton::SolverData(1e2, 1.e-9, 1.e-4);
    this->param.newton_solver_data.print_iterations = print_solver_info;
    this->param.solver_data         = SolverData(1e3, 1.e-14, 1.e-8, LinearSolver::FGMRES, 30);
    this->param.preconditioner      = preconditioner;
    this->param.multigrid_data.type = MultigridType::phMG;
    this->param.multigrid_coarse_level_min_jacobian = multigrid_coarse_level_min_jacobian;
    this->param.multigrid_level_invalid_jacobian_treatment =
      multigrid_level_invalid_jacobian_treatment;

    this->param.multigrid_data.p_sequence             = PSequenceType::DecreaseByOne; // Bisect;
    this->param.multigrid_data.smoother_data.smoother = MultigridSmoother::Chebyshev;
    this->param.multigrid_data.smoother_data.preconditioner = PreconditionerSmoother::PointJacobi;
    this->param.multigrid_data.smoother_data.iterations     = 12;
    this->param.multigrid_data.smoother_data.relaxation_factor = 0.8; // Jacobi,    default: 0.8
    this->param.multigrid_data.smoother_data.smoothing_range   = 60;  // Chebyshev, default: 20
    this->param.multigrid_data.smoother_data.iterations_eigenvalue_estimation =
      20; // Chebyshev, default: 20

    this->param.multigrid_data.coarse_problem.solver = MultigridCoarseGridSolver::GMRES;
    this->param.multigrid_data.coarse_problem.solver_data =
      SolverData(1e3, 1.e-12, 1.e-3, LinearSolver::Undefined, 30);

    this->param.multigrid_data.coarse_problem.preconditioner =
      MultigridCoarseGridPreconditioner::AMG;

#ifdef DEAL_II_WITH_TRILINOS
    this->param.multigrid_data.coarse_problem.amg_data.amg_operator_type =
      AMGOperatorType::Elasticity;

    this->param.multigrid_data.coarse_problem.amg_data.ml_data.elliptic = true;
    this->param.multigrid_data.coarse_problem.amg_data.ml_data.higher_order_elements =
      this->param.degree > 1;
    this->param.multigrid_data.coarse_problem.amg_data.ml_data.n_cycles              = 1;
    this->param.multigrid_data.coarse_problem.amg_data.ml_data.w_cycle               = false;
    this->param.multigrid_data.coarse_problem.amg_data.ml_data.aggregation_threshold = 1e-4;
    this->param.multigrid_data.coarse_problem.amg_data.ml_data.smoother_sweeps       = 12;
    this->param.multigrid_data.coarse_problem.amg_data.ml_data.smoother_overlap      = 2;
    this->param.multigrid_data.coarse_problem.amg_data.ml_data.smoother_type         = "Chebyshev";
    this->param.multigrid_data.coarse_problem.amg_data.ml_data.coarse_type           = "Amesos-KLU";
#endif

    this->param.update_preconditioner                         = true;
    this->param.update_preconditioner_every_time_steps        = 1;
    this->param.update_preconditioner_every_newton_iterations = 5;
    this->param.update_preconditioner_once_newton_converged   = true;
  }

  void
  create_grid(Grid<dim> &                                       grid,
              std::shared_ptr<dealii::Mapping<dim>> &           mapping,
              std::shared_ptr<MultigridMappings<dim, Number>> & multigrid_mappings) final
  {
    auto const lambda_create_triangulation =
      [&](dealii::Triangulation<dim, dim> &                        tria,
          std::vector<dealii::GridTools::PeriodicFacePair<
            typename dealii::Triangulation<dim>::cell_iterator>> & periodic_face_pairs,
          unsigned int const                                       global_refinements,
          std::vector<unsigned int> const &                        vector_local_refinements) {
        (void)periodic_face_pairs;

        // left-bottom-front and right-top-back point
        dealii::Point<dim> p1, p2;

        for(unsigned d = 0; d < dim; d++)
          p1[d] = 0.0;

        p2[0] = this->length;
        p2[1] = this->height;
        if(dim == 3)
          p2[2] = this->width;

        std::vector<unsigned int> repetitions(dim);
        repetitions[0] = this->repetitions0;
        repetitions[1] = this->repetitions1;
        if(dim == 3)
          repetitions[2] = this->repetitions2;

        if(this->param.grid.element_type == ElementType::Hypercube)
        {
          dealii::GridGenerator::subdivided_hyper_rectangle(
            tria, repetitions, p1, p2, false /* colorize */);
        }
        else if(this->param.grid.element_type == ElementType::Simplex)
        {
          dealii::Triangulation<dim, dim> tria_hypercube;
          dealii::GridGenerator::subdivided_hyper_rectangle(
            tria_hypercube, repetitions, p1, p2, false /* colorize */);

          dealii::GridGenerator::convert_hypercube_to_simplex_mesh(tria_hypercube, tria);
        }
        else
        {
          AssertThrow(false, dealii::ExcMessage("Not implemented."));
        }

        /*
         * illustration of 2d geometry / boundary ids:
         *
         *                  bid = 0
         *      ________________________________
         *     |                                |
         *     | bid = 1                        | bid = 2
         *     |________________________________|
         *
         *                  bid = 3
         *
         * in the 3d case: face at z = 0 has bid = 4, the other face has bid = 0 (as the top face in
         * the figure above).
         *
         */
        for(auto cell : tria)
        {
          for(auto const & face : cell.face_indices())
          {
            // left face
            if(std::fabs(cell.face(face)->center()(0) - 0.0) < 1e-8)
            {
              cell.face(face)->set_all_boundary_ids(1);
            }

            // right face
            if(std::fabs(cell.face(face)->center()(0) - this->length) < 1e-8)
            {
              cell.face(face)->set_all_boundary_ids(2);
            }

            // lower face
            if(std::fabs(cell.face(face)->center()(1) - 0.0) < 1e-8)
            {
              cell.face(face)->set_all_boundary_ids(3);
            }

            // back face
            if(dim == 3)
            {
              if(std::fabs(cell.face(face)->center()(2) - 0.0) < 1e-8)
              {
                cell.face(face)->set_all_boundary_ids(4);
              }
            }
          }
        }

        if(vector_local_refinements.size() > 0)
          refine_local(tria, vector_local_refinements);

        if(global_refinements > 0)
          tria.refine_global(global_refinements);

        // Apply manifold map on a uniform cube
        unsigned int const frequency = 1;
        if(std::abs(this->length - this->height) < 1e-12)
          if(dim == 2 or std::abs(this->length - this->width) < 1e-12)
            apply_deformed_cube_manifold(tria, 0.0, this->length, mapping_strength, frequency);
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

    if(adaptive_refinement && this->param.grid.element_type == ElementType::Hypercube)
    {
      // Flag all cells touching one of the boundaries with a face.
      std::vector<dealii::types::boundary_id> refine_bdry_id = {1, 3};
      bool constexpr n_adaptive_refinements                  = 2;
      for(unsigned int i = 0; i < n_adaptive_refinements; ++i)
      {
        for(auto const & cell : grid.triangulation->active_cell_iterators())
        {
          for(auto const face : cell->face_indices())
          {
            if(cell->at_boundary(face))
            {
              if(std::find(refine_bdry_id.begin(),
                           refine_bdry_id.end(),
                           cell->face(face)->boundary_id()) != refine_bdry_id.end())
              {
                if(not cell->refine_flag_set())
                {
                  cell->clear_coarsen_flag();
                  cell->set_refine_flag();
                }
              }
            }
          }
        }
        grid.triangulation->prepare_coarsening_and_refinement();
        grid.triangulation->execute_coarsening_and_refinement();
      }

      // Update coarse_triangulations after adaptive refinement.
      if(this->param.involves_h_multigrid())
      {
        GridUtilities::create_coarse_triangulations_after_coarsening_and_refinement(
          *grid.triangulation,
          grid.periodic_face_pairs,
          grid.coarse_triangulations,
          grid.coarse_periodic_face_pairs,
          this->param.grid,
          false /* preserve_boundary_cells */);
      }

      // Fill coarse mappings based on fine mapping.
      std::shared_ptr<dealii::Mapping<dim>> coarse_mapping;
      if(this->param.involves_h_multigrid())
      {
        GridUtilities::create_mapping(coarse_mapping,
                                      this->param.grid.element_type,
                                      this->param.mapping_degree_coarse_grids);
      }
      multigrid_mappings =
        std::make_shared<MultigridMappings<dim, Number>>(mapping, coarse_mapping);
    }
  }

  void
  set_boundary_descriptor() final
  {
    typedef typename std::pair<dealii::types::boundary_id, std::shared_ptr<dealii::Function<dim>>>
                                                                                  pair;
    typedef typename std::pair<dealii::types::boundary_id, dealii::ComponentMask> pair_mask;

    // exterior support
    Structure::RobinParameters const robin_parameters(true /* velocity_normal_projection */,
                                                      true /* displacement_normal_projection */,
                                                      dashpot_coefficient,
                                                      spring_coefficient,
                                                      exterior_pressure,
                                                      0.0 /* pressure_ramp_time */);

    this->boundary_descriptor->robin_bc.insert(std::make_pair(0, robin_parameters));

    // left face
    std::vector<bool> mask_left = {true, clamp_at_left_boundary};
    if(dim == 3)
    {
      mask_left.resize(3);
      mask_left[2] = clamp_at_left_boundary;
    }
    this->boundary_descriptor->dirichlet_bc.insert(
      pair(1, new dealii::Functions::ZeroFunction<dim>(dim)));
    this->boundary_descriptor->dirichlet_bc_initial_acceleration.insert(
      pair(1, new dealii::Functions::ZeroFunction<dim>(dim)));

    this->boundary_descriptor->dirichlet_bc_component_mask.insert(pair_mask(1, mask_left));

    // right face: Dirichlet or Neumann BC
    bool const load_ramping = this->param.problem_type == ProblemType::QuasiStatic or
                              this->param.problem_type == ProblemType::InverseAnalysis;

    if(boundary_type == BoundaryType::Dirichlet)
    {
      std::vector<bool> mask_right = {true, clamp_at_right_boundary};
      if(dim == 3)
      {
        mask_right.resize(3);
        mask_right[2] = clamp_at_right_boundary;
      }

      bool const unsteady = (this->param.problem_type == ProblemType::Unsteady);
      this->boundary_descriptor->dirichlet_bc.insert(
        pair(2,
             new DisplacementDBC<dim>(displacement,
                                      load_ramping,
                                      unsteady,
                                      true /* is_displacement_else_acceleration */,
                                      end_time)));
      this->boundary_descriptor->dirichlet_bc_initial_acceleration.insert(
        pair(2,
             new DisplacementDBC<dim>(displacement,
                                      load_ramping,
                                      unsteady,
                                      false /* is_displacement_else_acceleration */,
                                      end_time)));

      this->boundary_descriptor->dirichlet_bc_component_mask.insert(pair_mask(2, mask_right));
    }
    else if(boundary_type == BoundaryType::Neumann)
    {
      this->boundary_descriptor->neumann_bc.insert(
        pair(2, new AreaForce<dim>(area_force, load_ramping)));
    }
    else
    {
      AssertThrow(false, dealii::ExcMessage("not implemented."));
    }

    // lower/upper face (3d: front/back face)
    if(clamp_at_left_boundary or clamp_at_right_boundary)
    {
      this->boundary_descriptor->neumann_bc.insert(
        pair(3, new dealii::Functions::ZeroFunction<dim>(dim)));

      if(dim == 3)
      {
        this->boundary_descriptor->neumann_bc.insert(
          pair(4, new dealii::Functions::ZeroFunction<dim>(dim)));
      }
    }
    else // we need to apply additional boundary conditions to suppress rigid body motion
    {
      if(dim == 2)
      {
        this->boundary_descriptor->dirichlet_bc.insert(
          pair(3, new dealii::Functions::ZeroFunction<dim>(dim)));
        this->boundary_descriptor->dirichlet_bc_initial_acceleration.insert(
          pair(3, new dealii::Functions::ZeroFunction<dim>(dim)));

        std::vector<bool> mask_y = {false, true};
        this->boundary_descriptor->dirichlet_bc_component_mask.insert(pair_mask(3, mask_y));
      }
      if(dim == 3)
      {
        this->boundary_descriptor->dirichlet_bc.insert(
          pair(3, new dealii::Functions::ZeroFunction<dim>(dim)));
        this->boundary_descriptor->dirichlet_bc_initial_acceleration.insert(
          pair(3, new dealii::Functions::ZeroFunction<dim>(dim)));

        std::vector<bool> mask_y = {false, true, false};
        this->boundary_descriptor->dirichlet_bc_component_mask.insert(pair_mask(3, mask_y));

        this->boundary_descriptor->dirichlet_bc.insert(
          pair(4, new dealii::Functions::ZeroFunction<dim>(dim)));
        this->boundary_descriptor->dirichlet_bc_initial_acceleration.insert(
          pair(4, new dealii::Functions::ZeroFunction<dim>(dim)));

        std::vector<bool> mask_z = {false, false, true};
        this->boundary_descriptor->dirichlet_bc_component_mask.insert(pair_mask(4, mask_z));
      }
    }
  }

  void
  set_material_descriptor() final
  {
    typedef std::pair<dealii::types::material_id, std::shared_ptr<MaterialData>> Pair;

    if(material_type == MaterialType::StVenantKirchhoff)
    {
      Type2D const two_dim_type = Type2D::PlaneStress;
      this->material_descriptor->insert(
        Pair(0,
             new StVenantKirchhoffData<dim>(material_type, E_modul, poisson_ratio, two_dim_type)));
    }
    else if(material_type == MaterialType::IncompressibleNeoHookean)
    {
      Type2D const two_dim_type  = Type2D::Undefined;
      double const shear_modulus = 1.0e2;
      double const nu            = 0.49;
      double const bulk_modulus  = shear_modulus * 2.0 * (1.0 + nu) / (3.0 * (1.0 - 2.0 * nu));

      this->material_descriptor->insert(Pair(0,
                                             new IncompressibleNeoHookeanData<dim>(material_type,
                                                                                   shear_modulus,
                                                                                   bulk_modulus,
                                                                                   two_dim_type)));
    }
    else if(material_type == MaterialType::CompressibleNeoHookean)
    {
      Type2D const two_dim_type  = Type2D::Undefined;
      double const shear_modulus = 1.0e2;
      double const nu            = 0.3;
      double const lambda        = shear_modulus * 2.0 * nu / (1.0 - 2.0 * nu);

      this->material_descriptor->insert(Pair(
        0,
        new CompressibleNeoHookeanData<dim>(material_type, shear_modulus, lambda, two_dim_type)));
    }
    else if(material_type == MaterialType::IncompressibleFibrousTissue)
    {
      Type2D const two_dim_type  = Type2D::Undefined;
      double const shear_modulus = 1.0e2;
      double const nu            = 0.49;
      double const bulk_modulus  = shear_modulus * 2.0 * (1.0 + nu) / (3.0 * (1.0 - 2.0 * nu));

      // Parameters corresponding to aortic tissue might be found in
      // [Weisbecker et al., J Mech Behav Biomed Mater 12, 2012] or
      // [Rolf-Pissarczyk et al., Comput Methods Appl Mech Eng 373, 2021].
      // a = 3.62, b = 34.3 for medial tissue lead to the H_ii below,
      // while the k_1 coefficient is scaled relative to the shear modulus
      // (for medial tissue, e.g., 62.1 kPa) used in the other cases here.
      double const fiber_angle_phi_in_degree = 27.47;                          // [deg]
      double const fiber_H_11                = 0.9168;                         // [-]
      double const fiber_H_22                = 0.0759;                         // [-]
      double const fiber_H_33                = 0.0073;                         // [-]
      double const fiber_k_1                 = 1.4e3 / 62.1e3 * shear_modulus; // [Pa]
      double const fiber_k_2                 = 22.1;                           // [-]
      double const fiber_switch_limit        = 1.0;                            // [-]

      this->material_descriptor->insert(
        Pair(0,
             new IncompressibleFibrousTissueData<dim>(material_type,
                                                      shear_modulus,
                                                      bulk_modulus,
                                                      fiber_angle_phi_in_degree,
                                                      fiber_H_11,
                                                      fiber_H_22,
                                                      fiber_H_33,
                                                      fiber_k_1,
                                                      fiber_k_2,
                                                      fiber_switch_limit,
                                                      nullptr /* e1_orientations */,
                                                      nullptr /* e2_orientations */,
                                                      nullptr /* stiffness_scaling */,
                                                      nullptr /* robin_k_scaling */,
                                                      {},
                                                      0.0 /* point_tolerance */,
                                                      two_dim_type)));
    }
    else
    {
      AssertThrow(false, dealii::ExcMessage("Material type is not expected in application."));
    }
  }

  void
  set_field_functions() final
  {
    bool load_ramping = this->param.problem_type == ProblemType::QuasiStatic or
                        this->param.problem_type == ProblemType::InverseAnalysis;

    if(use_volume_force)
      this->field_functions->right_hand_side.reset(
        new VolumeForce<dim>(this->volume_force, load_ramping));
    else
      this->field_functions->right_hand_side.reset(new dealii::Functions::ZeroFunction<dim>(dim));

    this->field_functions->initial_displacement.reset(
      new dealii::Functions::ZeroFunction<dim>(dim));
    this->field_functions->initial_velocity.reset(new dealii::Functions::ZeroFunction<dim>(dim));
  }

  std::shared_ptr<PostProcessor<dim, Number>>
  create_postprocessor() final
  {
    PostProcessorData<dim> pp_data;
    pp_data.output_data.time_control_data.is_active        = this->output_parameters.write;
    pp_data.output_data.time_control_data.start_time       = start_time;
    pp_data.output_data.time_control_data.trigger_interval = (end_time - start_time) / 20.0;
    pp_data.output_data.directory                    = this->output_parameters.directory + "vtu/";
    pp_data.output_data.filename                     = this->output_parameters.filename;
    pp_data.output_data.write_displacement_magnitude = true;
    pp_data.output_data.write_displacement_jacobian  = true;
    pp_data.output_data.write_max_principal_stress   = true;
    pp_data.output_data.write_max_fiber_stretch      = true;

    bool const orientation_available = material_type == MaterialType::IncompressibleFibrousTissue;
    pp_data.output_data.write_E1_orientation         = orientation_available;
    pp_data.output_data.write_E2_orientation         = orientation_available;
    pp_data.output_data.write_traction_local_full    = orientation_available;
    pp_data.output_data.write_traction_local_normal  = orientation_available;
    pp_data.output_data.write_traction_local_inplane = orientation_available;

    pp_data.output_data.write_higher_order = true;
    pp_data.output_data.degree             = this->param.degree;

    pp_data.output_data.write_inverse_analysis_vtu    = true;
    pp_data.output_data.write_inverse_analysis_binary = true;

    // The analytical solution is only valid for linear elasticity with a
    // uniaxial stress state.
    bool const analytical_solution_available =
      not large_deformation and problem_type != ProblemType::Unsteady and
      problem_type != ProblemType::InverseAnalysis and not use_volume_force and
      spring_coefficient == 0.0 and exterior_pressure == 0.0;

    pp_data.error_data.time_control_data.is_active        = analytical_solution_available;
    pp_data.error_data.time_control_data.start_time       = start_time;
    pp_data.error_data.time_control_data.trigger_interval = (end_time - start_time) * 0.25;
    pp_data.error_data.calculate_relative_errors          = true;
    double const axial_strain =
      boundary_type == BoundaryType::Dirichlet ? displacement / length : area_force / E_modul;
    pp_data.error_data.analytical_solution =
      std::make_shared<SolutionUniaxialStress<dim>>(axial_strain, poisson_ratio);

    // Norms of the solution serve as reference values in tests. For unsteady
    // problems, the prescribed displacement is maximum at the times considered.
    pp_data.solution_norms_data.time_control_data.start_time =
      start_time + (end_time - start_time) * 0.25;
    pp_data.solution_norms_data.time_control_data.trigger_interval = (end_time - start_time) * 0.5;
    pp_data.solution_norms_data.time_control_data.is_active =
      GeneralParameters(this->parameter_file, true /* gpu_is_implemented */).is_test;
    pp_data.solution_norms_data.print_stress_and_strain_energy =
      problem_type != ProblemType::InverseAnalysis;

    std::shared_ptr<PostProcessor<dim, Number>> post(
      new PostProcessor<dim, Number>(pp_data, this->mpi_comm));

    return post;
  }

  double length = 1.0, height = 1.0, width = 1.0;

  bool use_volume_force  = true;
  bool large_deformation = true;

  bool pull_back_traction = false;

  bool spatial_integration     = false;
  bool force_material_residual = false;
  bool stable_formulation      = true;

  InvalidJacobianTreatment invalid_jacobian_treatment = InvalidJacobianTreatment::None;
  double                   jacobian_tolerance         = 1.0e-3;
  MultigridLevelInvalidJacobianTreatment multigrid_level_invalid_jacobian_treatment =
    MultigridLevelInvalidJacobianTreatment::SameAsFine;
  double     multigrid_coarse_level_min_jacobian = 0.0;
  bool       print_solver_info                   = false;
  CacheLevel cache_level                         = CacheLevel::None;

  bool const clamp_at_right_boundary = false;
  bool const clamp_at_left_boundary  = false;

  double volume_force = 1.0;

  enum class BoundaryType
  {
    Dirichlet,
    Neumann
  };
  BoundaryType boundary_type = BoundaryType::Dirichlet;
  ProblemType  problem_type  = ProblemType::Unsteady;

  double weak_damping_coefficient = 0.0;

  Preconditioner preconditioner         = Preconditioner::Multigrid;
  unsigned int   min_degree_matrix_free = 1;

  double displacement = 1.0; // "Dirichlet"
  double area_force   = 1.0; // "Neumann"

  double load_increment = 0.1;

  double spring_coefficient  = 0.0;
  double dashpot_coefficient = 0.0;
  double exterior_pressure   = 0.0;

  bool use_matrix_based_operator = false;

  // mesh parameters
  bool               adaptive_refinement = false;
  unsigned int const repetitions0 = 1, repetitions1 = 1, repetitions2 = 1;

  MaterialType material_type = MaterialType::StVenantKirchhoff;
  double const E_modul       = 200.0;
  double const poisson_ratio = 0.3;

  double const start_time = 0.0;
  double const end_time   = 100.0;

  double const density = 0.001;

  double mapping_strength = 0.0;

  FixedPointSolver::AccelerationMethod inverse_analysis_acceleration_method_ramp =
    FixedPointSolver::AccelerationMethod::FixedRelaxation;
  FixedPointSolver::AccelerationMethod inverse_analysis_acceleration_method_final =
    FixedPointSolver::AccelerationMethod::IQN_ILS;
  bool inverse_analysis_extrapolation     = true;
  bool inverse_analysis_springs_at_target = false;
};

} // namespace Structure

} // namespace ExaDG

#include <exadg/structure/user_interface/implement_get_application.h>

#endif /* APPLICATIONS_STRUCTURE_BAR_APPLICATION_H_ */
