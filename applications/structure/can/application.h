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

#ifndef APPLICATIONS_STRUCTURE_CAN_APPLICATION_H_
#define APPLICATIONS_STRUCTURE_CAN_APPLICATION_H_

namespace ExaDG
{
namespace Structure
{
template<int dim>
class DisplacementDBC : public dealii::Function<dim>
{
public:
  DisplacementDBC(double displacement, bool incremental_loading)
    : dealii::Function<dim>(dim),
      displacement(displacement),
      incremental_loading(incremental_loading)
  {
  }

  double
  value(dealii::Point<dim> const & p, unsigned int const c) const final
  {
    (void)p;

    double factor = 1.0;
    if(incremental_loading)
      factor = this->get_time();

    if(c == 2)
      return factor * displacement;
    else
      return 0.0;
  }

private:
  double const displacement;
  bool const   incremental_loading;
};

template<int dim>
class AreaForce : public dealii::Function<dim>
{
public:
  AreaForce(double force, bool incremental_loading)
    : dealii::Function<dim>(dim), force(force), incremental_loading(incremental_loading)
  {
  }

  double
  value(dealii::Point<dim> const & p, unsigned int const c) const final
  {
    (void)p;

    double factor = 1.0;
    if(incremental_loading)
      factor = this->get_time();

    if(c == 2)
      return factor * force; // area_force in z-direction
    else
      return 0.0;
  }

private:
  double const force;
  bool const   incremental_loading;
};

template<int dim>
class VolumeForce : public dealii::Function<dim>
{
public:
  VolumeForce(double volume_force) : dealii::Function<dim>(dim), volume_force(volume_force)
  {
  }

  double
  value(dealii::Point<dim> const & p, unsigned int const c) const final
  {
    (void)p;

    if(c == 2)
      return volume_force; // volume_force in z-direction
    else
      return 0.0;
  }

private:
  double const volume_force;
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

    prm.enter_subsection("Application");
    {
      prm.add_parameter("InnerRadius", inner_radius, "Inner radius.");
      prm.add_parameter("OuterRadius", outer_radius, "Outer radius.");
      prm.add_parameter("Height", height, "Height.");
      prm.add_parameter("UseVolumeForce", use_volume_force, "Use volume force.");
      prm.add_parameter("VolumeForce", volume_force, "Volume force.");
      prm.add_parameter("BoundaryType",
                        boundary_type,
                        "Type of boundary condition, Dirichlet vs Neumann.");
      prm.add_parameter("Displacement",
                        displacement,
                        "Diplacement of right boundary in case of Dirichlet BC.");
      prm.add_parameter("Traction",
                        area_force,
                        "Traction acting on right boundary in case of Neumann BC.");
      prm.add_parameter("MaterialType",
                        material_type,
                        "StVenantKirchhoff, IncompressibleNeoHookean, or CompressibleNeoHookean.");
      prm.add_parameter("LoadIncrement",
                        load_increment,
                        "Load increment used in QuasiStatic solver.",
                        dealii::Patterns::Double(1.0e-6, 1.0),
                        false);
      prm.add_parameter("MappingDegree",
                        mapping_degree,
                        "Polynomial degree of geometric mapping (0 uses FE degree).",
                        dealii::Patterns::Integer(0, 15),
                        false);
      prm.add_parameter("CacheLevel", cache_level, "Data stored in the integration points.");
      prm.add_parameter("StableFormulation",
                        stable_formulation,
                        "Use a stable formulation.",
                        dealii::Patterns::Bool(),
                        false);
      prm.add_parameter("ForceMaterialResidual",
                        force_material_residual,
                        "Force evaluation of material residual.",
                        dealii::Patterns::Bool(),
                        false);
      prm.add_parameter(
        "InvalidJacobianTreatment",
        invalid_jacobian_treatment,
        "Treatment of inadmissible deformation states with J <= JacobianTolerance.");
      prm.add_parameter("JacobianTolerance",
                        jacobian_tolerance,
                        "Lower bound on J = det(F) for admissible deformation states.",
                        dealii::Patterns::Double(1.0e-12, 0.9999),
                        false);
      prm.add_parameter("MultigridLevelInvalidJacobianTreatment",
                        multigrid_level_invalid_jacobian_treatment,
                        "Treatment of inadmissible deformation states on MG levels.");
      prm.add_parameter("MultigridCoarseLevelMinJacobian",
                        multigrid_coarse_level_min_jacobian,
                        "Min. J on coarse MG levels for finite strains (0 = off).",
                        dealii::Patterns::Double(0.0, 0.9999),
                        false);
      prm.add_parameter("PrintSolverInfo",
                        print_solver_info,
                        "Print Newton and MG level linearization info.",
                        dealii::Patterns::Bool(),
                        false);
    }
    prm.leave_subsection();
  }

private:
  void
  set_parameters() final
  {
    this->param.problem_type               = ProblemType::QuasiStatic; // Steady;
    this->param.body_force                 = use_volume_force;
    this->param.large_deformation          = true;
    this->param.pull_back_body_force       = false;
    this->param.pull_back_traction         = false;
    this->param.cache_level                = cache_level;
    this->param.stable_formulation         = stable_formulation;
    this->param.force_material_residual    = force_material_residual;
    this->param.invalid_jacobian_treatment = invalid_jacobian_treatment;
    this->param.jacobian_tolerance         = jacobian_tolerance;

    this->param.grid.triangulation_type = TriangulationType::Distributed;
    this->param.mapping_degree          = mapping_degree == 0 ? this->param.degree : mapping_degree;
    this->param.mapping_degree_coarse_grids = this->param.mapping_degree;

    this->param.load_increment = load_increment;

    this->param.newton_solver_data                  = Newton::SolverData(1e3, 1.e-10, 1.e-6);
    this->param.newton_solver_data.print_iterations = print_solver_info;
    this->param.solver_data =
      SolverData(1e3,
                 1.e-14,
                 1.e-6,
                 material_type == MaterialType::StVenantKirchhoff ? LinearSolver::CG :
                                                                    LinearSolver::FGMRES,
                 100);
    this->param.preconditioner                      = Preconditioner::Multigrid;
    this->param.multigrid_coarse_level_min_jacobian = multigrid_coarse_level_min_jacobian;
    this->param.multigrid_level_invalid_jacobian_treatment =
      multigrid_level_invalid_jacobian_treatment;
    this->param.update_preconditioner                  = true;
    this->param.update_preconditioner_every_time_steps = 1;
    this->param.update_preconditioner_every_newton_iterations =
      this->param.newton_solver_data.max_iter;
    this->param.update_preconditioner_once_newton_converged = true;
    this->param.multigrid_data.type                         = MultigridType::hpMG;
    this->param.multigrid_data.coarse_problem.solver        = MultigridCoarseGridSolver::CG;
    this->param.multigrid_data.coarse_problem.preconditioner =
      MultigridCoarseGridPreconditioner::AMG;
  }

  void
  create_grid(Grid<dim> &                                       grid,
              std::shared_ptr<dealii::Mapping<dim>> &           mapping,
              std::shared_ptr<MultigridMappings<dim, Number>> & multigrid_mappings) final
  {
    AssertThrow(dim == 3, dealii::ExcMessage("This application only makes sense for dim=3."));

    auto const lambda_create_triangulation = [&](dealii::Triangulation<dim, dim> & tria,
                                                 std::vector<dealii::GridTools::PeriodicFacePair<
                                                   typename dealii::Triangulation<
                                                     dim>::cell_iterator>> & periodic_face_pairs,
                                                 unsigned int const          global_refinements,
                                                 std::vector<unsigned int> const &
                                                   vector_local_refinements) {
      (void)periodic_face_pairs;
      (void)vector_local_refinements;

      AssertThrow(
        this->param.grid.triangulation_type != TriangulationType::FullyDistributed,
        dealii::ExcMessage(
          "Manifolds might not be applied correctly for TriangulationType::FullyDistributed. "
          "Try to use another triangulation type, or try to fix these limitations in ExaDG or deal.II."));

      dealii::GridGenerator::cylinder_shell(tria, height, inner_radius, outer_radius);

      // 0 = bottom ; 1 = top ; 2 = inner and outer radius
      for(auto cell : tria.cell_iterators())
      {
        for(auto const & f : cell->face_indices())
        {
          if(cell->face(f)->at_boundary())
          {
            dealii::Point<dim> const face_center = cell->face(f)->center();

            // bottom
            if(dim == 3 and std::abs(face_center[dim - 1] - 0.0) < 1.e-8)
            {
              cell->face(f)->set_boundary_id(0);
            }
            // top
            else if(dim == 3 and std::abs(face_center[dim - 1] - height) < 1.e-8)
            {
              cell->face(f)->set_boundary_id(1);
            }
            // inner radius and outer radius
            else
            {
              cell->face(f)->set_boundary_id(2);
            }
          }
        }
      }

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

  void
  set_boundary_descriptor() final
  {
    typedef typename std::pair<dealii::types::boundary_id, std::shared_ptr<dealii::Function<dim>>>
                                                                                  pair;
    typedef typename std::pair<dealii::types::boundary_id, dealii::ComponentMask> pair_mask;

    // Dirichlet BC at the bottom (boundary_id = 0)
    //     std::vector<bool> mask_lower = {false, false, true}; // let boundary slide in x-y-plane
    std::vector<bool> mask_lower = {true, true, true}; // clamp boundary, i.e., fix all directions
    this->boundary_descriptor->dirichlet_bc.insert(
      pair(0, new dealii::Functions::ZeroFunction<dim>(dim)));
    this->boundary_descriptor->dirichlet_bc_initial_acceleration.insert(
      pair(0, new dealii::Functions::ZeroFunction<dim>(dim)));

    this->boundary_descriptor->dirichlet_bc_component_mask.insert(pair_mask(0, mask_lower));

    // BC at the top (boundary_id = 1)
    bool const incremental_loading = (this->param.problem_type == ProblemType::QuasiStatic);
    if(boundary_type == BoundaryType::Dirichlet)
    {
      std::vector<bool> mask_upper = {false, false, true}; // let boundary slide in x-y-plane
      //      std::vector<bool> mask_upper = {true, true, true}; // clamp boundary, i.e., fix all
      //      directions
      this->boundary_descriptor->dirichlet_bc.insert(
        pair(1, new DisplacementDBC<dim>(displacement, incremental_loading)));
      // DisplacementDBC is a linearly increasing function, so the acceleration is zero.
      this->boundary_descriptor->dirichlet_bc_initial_acceleration.insert(
        pair(1, new dealii::Functions::ZeroFunction<dim>(dim)));

      this->boundary_descriptor->dirichlet_bc_component_mask.insert(pair_mask(1, mask_upper));
    }
    else if(boundary_type == BoundaryType::Neumann)
    {
      this->boundary_descriptor->neumann_bc.insert(
        pair(1, new AreaForce<dim>(area_force, incremental_loading)));
    }
    else
    {
      AssertThrow(false, dealii::ExcMessage("not implemented."));
    }

    // Neumann BC at the inner and outer radius (boundary_id = 2)
    this->boundary_descriptor->neumann_bc.insert(
      pair(2, new dealii::Functions::ZeroFunction<dim>(dim)));
  }

  void
  set_material_descriptor() final
  {
    typedef std::pair<dealii::types::material_id, std::shared_ptr<MaterialData>> Pair;

    double const youngs_modulus = 200.0e9;
    double const poissons_ratio = 0.3;
    Type2D const two_dim_type   = Type2D::PlaneStress;

    if(material_type == MaterialType::StVenantKirchhoff)
    {
      this->material_descriptor->insert(Pair(0,
                                             new StVenantKirchhoffData<dim>(material_type,
                                                                            youngs_modulus,
                                                                            poissons_ratio,
                                                                            two_dim_type)));
    }
    else if(material_type == MaterialType::IncompressibleNeoHookean)
    {
      double const shear_modulus = youngs_modulus / (2.0 * (1.0 + poissons_ratio));
      double const bulk_modulus  = youngs_modulus / (3.0 * (1.0 - 2.0 * poissons_ratio));
      this->material_descriptor->insert(Pair(0,
                                             new IncompressibleNeoHookeanData<dim>(material_type,
                                                                                   shear_modulus,
                                                                                   bulk_modulus,
                                                                                   two_dim_type)));
    }
    else if(material_type == MaterialType::CompressibleNeoHookean)
    {
      double const shear_modulus = youngs_modulus / (2.0 * (1.0 + poissons_ratio));
      double const lambda =
        youngs_modulus * poissons_ratio / ((1.0 + poissons_ratio) * (1.0 - 2.0 * poissons_ratio));
      this->material_descriptor->insert(Pair(
        0,
        new CompressibleNeoHookeanData<dim>(material_type, shear_modulus, lambda, two_dim_type)));
    }
    else
    {
      AssertThrow(false, dealii::ExcMessage("Material type is not expected in can application."));
    }
  }

  void
  set_field_functions() final
  {
    if(use_volume_force)
      this->field_functions->right_hand_side.reset(new VolumeForce<dim>(volume_force));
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
    pp_data.output_data.time_control_data.is_active = this->output_parameters.write;
    pp_data.output_data.directory                   = this->output_parameters.directory + "vtu/";
    pp_data.output_data.filename                    = this->output_parameters.filename;
    pp_data.output_data.write_higher_order          = false;
    pp_data.output_data.degree                      = this->param.degree;

    std::shared_ptr<PostProcessor<dim, Number>> post(
      new PostProcessor<dim, Number>(pp_data, this->mpi_comm));

    return post;
  }

  double inner_radius = 0.8, outer_radius = 1.0, height = 1.0;

  bool use_volume_force = true;

  double volume_force = 1.0;

  enum class BoundaryType
  {
    Dirichlet,
    Neumann
  };
  BoundaryType boundary_type = BoundaryType::Dirichlet;


  double displacement = 0.2; // "Dirichlet"
  double area_force   = 1.0; // "Neumann"

  MaterialType material_type           = MaterialType::StVenantKirchhoff;
  double       load_increment          = 0.1;
  unsigned int mapping_degree          = 1;
  CacheLevel   cache_level             = CacheLevel::None;
  bool         stable_formulation      = true;
  bool         force_material_residual = false;

  InvalidJacobianTreatment invalid_jacobian_treatment = InvalidJacobianTreatment::None;
  double                   jacobian_tolerance         = 1.0e-3;
  MultigridLevelInvalidJacobianTreatment multigrid_level_invalid_jacobian_treatment =
    MultigridLevelInvalidJacobianTreatment::SameAsFine;
  double multigrid_coarse_level_min_jacobian = 0.0;
  bool   print_solver_info                   = false;
};

} // namespace Structure

} // namespace ExaDG

#include <exadg/structure/user_interface/implement_get_application.h>

#endif /* APPLICATIONS_STRUCTURE_CAN_APPLICATION_H_ */
