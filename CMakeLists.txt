#########################################################################
#
#                 #######               ######  #######
#                 ##                    ##   ## ##
#                 #####   ##  ## #####  ##   ## ## ####
#                 ##       ####  ## ##  ##   ## ##   ##
#                 ####### ##  ## ###### ######  #######
#
#  ExaDG - High-Order Discontinuous Galerkin for the Exa-Scale
#
#  Copyright (C) 2021 by the ExaDG authors
#
#  This program is free software: you can redistribute it and/or modify
#  it under the terms of the GNU General Public License as published by
#  the Free Software Foundation, either version 3 of the License, or
#  (at your option) any later version.
#
#  This program is distributed in the hope that it will be useful,
#  but WITHOUT ANY WARRANTY; without even the implied warranty of
#  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
#  GNU General Public License for more details.
#
#  You should have received a copy of the GNU General Public License
#  along with this program. If not, see <https://www.gnu.org/licenses/>.
#
#########################################################################

CMAKE_MINIMUM_REQUIRED(VERSION 3.16)

SET(CMAKE_CXX_STANDARD 20)

ADD_SUBDIRECTORY(cmake)

PRINT_EXADG_HEADER()

# deal.II
FIND_PACKAGE(deal.II 9.7 QUIET
  HINTS ${deal.II_DIR} ${DEAL_II_DIR} ../ ../../ $ENV{DEAL_II_DIR}
  )
IF(NOT ${deal.II_FOUND})
  MESSAGE(FATAL_ERROR "\n"
    "*** Could not locate deal.II. ***\n\n"
    "You may want to either pass a flag -DDEAL_II_DIR=/path/to/deal.II to cmake\n"
    "or set an environment variable \"DEAL_II_DIR\" that contains this path."
    )
ENDIF()

# p4est
IF(NOT DEAL_II_WITH_P4EST)
  MESSAGE(FATAL_ERROR
    "\nExaDG requires a deal.II installation built with support for p4est but it appears to be missing!\n"
    )
ENDIF()

DEAL_II_INITIALIZE_CACHED_VARIABLES()

# Add info of git branch 
DEAL_II_QUERY_GIT_INFORMATION(EXADG)
CONFIGURE_FILE(
  ${CMAKE_SOURCE_DIR}/include/exadg/utilities/exadg_revision.h.in
  ${CMAKE_BINARY_DIR}/include/exadg/utilities/exadg_revision.h
  )

# Set the source files to be compiled
# The most expensive sources come first, such that parallel builds do not end
# with a few long compilations.
SET(TARGET_SRC
     include/exadg/structure/spatial_discretization/operators/nonlinear_operator_3d_double.cpp
     include/exadg/structure/spatial_discretization/operators/nonlinear_operator_3d_float.cpp
     include/exadg/structure/spatial_discretization/operators/nonlinear_operator_2d_double.cpp
     include/exadg/structure/spatial_discretization/operators/nonlinear_operator_2d_float.cpp
     include/exadg/structure/material/library/incompressible_fibrous_tissue_3d_double.cpp
     include/exadg/structure/material/library/incompressible_fibrous_tissue_3d_float.cpp
     include/exadg/structure/material/library/incompressible_fibrous_tissue_2d_double.cpp
     include/exadg/structure/material/library/incompressible_fibrous_tissue_2d_float.cpp
     include/exadg/matrix_free/portable/group_partitioner.cpp
     include/exadg/matrix_free/portable/rank_group.cpp
     include/exadg/matrix_free/portable/quadrature_point_operator_3d_double.cpp
     include/exadg/matrix_free/portable/quadrature_point_operator_3d_float.cpp
     include/exadg/matrix_free/portable/quadrature_point_operator_2d_double.cpp
     include/exadg/matrix_free/portable/quadrature_point_operator_2d_float.cpp
     include/exadg/operators/operator_base_3d_double.cpp
     include/exadg/operators/operator_base_3d_float.cpp
     include/exadg/operators/operator_base_2d_double.cpp
     include/exadg/operators/operator_base_2d_float.cpp
     include/exadg/compressible_navier_stokes/spatial_discretization/operator_3d.cpp
     include/exadg/compressible_navier_stokes/spatial_discretization/operator_2d.cpp
     include/exadg/compressible_navier_stokes/device/operator_device_3d_double.cpp
     include/exadg/compressible_navier_stokes/device/operator_device_3d_float.cpp
     include/exadg/compressible_navier_stokes/device/operator_device_2d_double.cpp
     include/exadg/compressible_navier_stokes/device/operator_device_2d_float.cpp
     include/exadg/structure/material/library/incompressible_neo_hookean_3d.cpp
     include/exadg/structure/material/library/incompressible_neo_hookean_2d.cpp
     include/exadg/incompressible_navier_stokes/spatial_discretization/spatial_operator_base.cpp
     include/exadg/structure/material/library/compressible_neo_hookean_3d.cpp
     include/exadg/structure/material/library/compressible_neo_hookean_2d.cpp
     include/exadg/acoustic_conservation_equations/spatial_discretization/spatial_operator.cpp
     include/exadg/convection_diffusion/spatial_discretization/operator.cpp
     include/exadg/utilities/evaluate_convergence_study.cpp
     include/exadg/utilities/timer_tree.cpp
     include/exadg/utilities/print_general_infos.cpp
     include/exadg/utilities/profiler.cpp
     include/exadg/utilities/check_input_file.cpp
     include/exadg/utilities/general_parameters.cpp
     include/exadg/time_integration/bdf_constants.cpp
     include/exadg/time_integration/ab_constants.cpp
     include/exadg/time_integration/am_constants.cpp
     include/exadg/time_integration/extrapolation_constants.cpp
     include/exadg/time_integration/time_int_base.cpp
     include/exadg/time_integration/restart_data.cpp
     include/exadg/time_integration/time_int_multistep_base.cpp
     include/exadg/time_integration/time_int_bdf_base.cpp
     include/exadg/time_integration/time_int_explicit_runge_kutta_base.cpp
     include/exadg/time_integration/butcher_tableau.cpp
     include/exadg/time_integration/runge_kutta_ode.cpp
     include/exadg/time_integration/time_int_gen_alpha_base.cpp
     include/exadg/grid/mapping_dof_vector.cpp
     include/exadg/grid/grid_utilities.cpp
     include/exadg/grid/grid_data.cpp
     include/exadg/functions_and_boundary_conditions/container_interface_data.cpp
     include/exadg/functions_and_boundary_conditions/linear_interpolation.cpp
     include/exadg/functions_and_boundary_conditions/interface_coupling.cpp
     include/exadg/solvers_and_preconditioners/portable/algebraic_multigrid.cpp
     include/exadg/solvers_and_preconditioners/portable/geometric_transfer.cpp
     include/exadg/solvers_and_preconditioners/portable/multigrid.cpp
     include/exadg/solvers_and_preconditioners/portable/augmented_operator.cpp
     include/exadg/solvers_and_preconditioners/portable/patch_preconditioner.cpp
     include/exadg/solvers_and_preconditioners/portable/polynomial_transfer.cpp
     include/exadg/solvers_and_preconditioners/multigrid/multigrid_preconditioner_base.cpp
     include/exadg/solvers_and_preconditioners/multigrid/multigrid_parameters.cpp
     include/exadg/solvers_and_preconditioners/solvers/solver_data.cpp
     include/exadg/solvers_and_preconditioners/solvers/sparse_direct_mumps_float.cpp
     include/exadg/solvers_and_preconditioners/multigrid/transfer.cpp
     include/exadg/solvers_and_preconditioners/nonlinear_solvers/fixed_point_solver.cpp
     include/exadg/postprocessor/time_control.cpp
     include/exadg/postprocessor/time_control_statistics.cpp
     include/exadg/postprocessor/error_calculation.cpp
     include/exadg/postprocessor/mean_scalar_calculation.cpp
     include/exadg/postprocessor/normal_flux_calculation.cpp
     include/exadg/postprocessor/lift_and_drag_calculation.cpp
     include/exadg/postprocessor/pressure_difference_calculation.cpp
     include/exadg/postprocessor/kinetic_energy_spectrum.cpp
     include/exadg/postprocessor/kinetic_energy_calculation.cpp
     include/exadg/postprocessor/particle_calculation.cpp
     include/exadg/postprocessor/statistics_manager.cpp
     include/exadg/operators/finite_element.cpp
     include/exadg/operators/mass_operator.cpp
     include/exadg/operators/boundary_mass_operator.cpp
     include/exadg/operators/inverse_mass_operator.cpp
     include/exadg/operators/solution_projection_between_triangulations.cpp
     include/exadg/operators/rhs_operator.cpp
     include/exadg/operators/navier_stokes_calculators.cpp
     include/exadg/operators/structure_calculators.cpp
     # Poisson equation
     include/exadg/poisson/user_interface/parameters.cpp
     include/exadg/poisson/spatial_discretization/operator.cpp
     include/exadg/poisson/spatial_discretization/laplace_operator.cpp
     include/exadg/poisson/preconditioners/multigrid_preconditioner.cpp
     include/exadg/poisson/postprocessor/postprocessor.cpp
     include/exadg/poisson/device/laplace_operator_device_2d_float.cpp
     include/exadg/poisson/device/laplace_operator_device_2d_double.cpp
     include/exadg/poisson/device/laplace_operator_device_3d_float.cpp
     include/exadg/poisson/device/laplace_operator_device_3d_double.cpp
     include/exadg/poisson/device/laplace_operator_device_vector_2d_float.cpp
     include/exadg/poisson/device/laplace_operator_device_vector_2d_double.cpp
     include/exadg/poisson/device/laplace_operator_device_vector_3d_float.cpp
     include/exadg/poisson/device/laplace_operator_device_vector_3d_double.cpp
     include/exadg/poisson/device/solver_2d_float.cpp
     include/exadg/poisson/device/solver_2d_double.cpp
     include/exadg/poisson/device/solver_3d_float.cpp
     include/exadg/poisson/device/solver_3d_double.cpp
     include/exadg/poisson/device/solver_vector_2d_float.cpp
     include/exadg/poisson/device/solver_vector_2d_double.cpp
     include/exadg/poisson/device/solver_vector_3d_float.cpp
     include/exadg/poisson/device/solver_vector_3d_double.cpp
     include/exadg/poisson/driver.cpp
     include/exadg/poisson/overset_grids/driver.cpp
     # convection-diffusion equation
     include/exadg/convection_diffusion/user_interface/parameters.cpp
     include/exadg/convection_diffusion/spatial_discretization/operators/convective_operator.cpp
     include/exadg/convection_diffusion/spatial_discretization/operators/diffusive_operator.cpp
     include/exadg/convection_diffusion/spatial_discretization/operators/combined_operator.cpp
     include/exadg/convection_diffusion/spatial_discretization/interface.cpp
     include/exadg/convection_diffusion/preconditioners/multigrid_preconditioner.cpp
     include/exadg/convection_diffusion/time_integration/time_int_bdf.cpp
     include/exadg/convection_diffusion/time_integration/time_int_explicit_runge_kutta.cpp
     include/exadg/convection_diffusion/time_integration/driver_steady_problems.cpp
     include/exadg/convection_diffusion/postprocessor/postprocessor.cpp
     include/exadg/postprocessor/output_generator_scalar.cpp
     include/exadg/postprocessor/pointwise_output_generator_base.cpp
     include/exadg/convection_diffusion/driver.cpp
     # incompressible Navier-Stokes equations
     include/exadg/incompressible_navier_stokes/user_interface/parameters.cpp
     include/exadg/incompressible_navier_stokes/user_interface/windkessel_model.cpp
     include/exadg/incompressible_navier_stokes/reduced_order_models/network_graph.cpp
     include/exadg/incompressible_navier_stokes/reduced_order_models/network_operator.cpp
     include/exadg/incompressible_navier_stokes/reduced_order_models/network_output_generator.cpp
     include/exadg/incompressible_navier_stokes/reduced_order_models/vascular_network.cpp
     include/exadg/incompressible_navier_stokes/reduced_order_models/vessel_1d.cpp
     include/exadg/incompressible_navier_stokes/spatial_discretization/operators/convective_operator.cpp
     include/exadg/incompressible_navier_stokes/spatial_discretization/operators/viscous_operator.cpp
     include/exadg/incompressible_navier_stokes/spatial_discretization/operators/gradient_operator.cpp
     include/exadg/incompressible_navier_stokes/spatial_discretization/operators/divergence_operator.cpp
     include/exadg/incompressible_navier_stokes/spatial_discretization/operators/rhs_operator.cpp
     include/exadg/incompressible_navier_stokes/spatial_discretization/operators/divergence_penalty_operator.cpp
     include/exadg/incompressible_navier_stokes/spatial_discretization/operators/continuity_penalty_operator.cpp
     include/exadg/incompressible_navier_stokes/spatial_discretization/operators/grad_div_operator.cpp
     include/exadg/incompressible_navier_stokes/spatial_discretization/operators/immersed_obstacle_coefficient.cpp
     include/exadg/incompressible_navier_stokes/spatial_discretization/operators/immersed_obstacle_inverse_mass.cpp
     include/exadg/incompressible_navier_stokes/spatial_discretization/operators/immersed_obstacle_kernel.cpp
     include/exadg/incompressible_navier_stokes/spatial_discretization/operators/momentum_operator.cpp
     include/exadg/incompressible_navier_stokes/spatial_discretization/operators/augmented_momentum_operator.cpp
     include/exadg/incompressible_navier_stokes/spatial_discretization/operators/projection_operator.cpp
     include/exadg/incompressible_navier_stokes/spatial_discretization/operators/velocity_operators_single_precision.cpp
     include/exadg/incompressible_navier_stokes/spatial_discretization/viscosity_model_base.cpp
     include/exadg/incompressible_navier_stokes/spatial_discretization/turbulence_model.cpp
     include/exadg/incompressible_navier_stokes/spatial_discretization/generalized_newtonian_model.cpp
     include/exadg/incompressible_navier_stokes/spatial_discretization/viscosity_model_functions.cpp
     include/exadg/incompressible_navier_stokes/spatial_discretization/operator_projection_methods.cpp
     include/exadg/incompressible_navier_stokes/spatial_discretization/operator_dual_splitting.cpp
     include/exadg/incompressible_navier_stokes/spatial_discretization/operator_consistent_splitting.cpp
     include/exadg/incompressible_navier_stokes/spatial_discretization/operator_pressure_correction.cpp
     include/exadg/incompressible_navier_stokes/spatial_discretization/operator_coupled.cpp
     include/exadg/incompressible_navier_stokes/spatial_discretization/calculators/streamfunction_calculator_rhs_operator.cpp
     include/exadg/incompressible_navier_stokes/device/augmented_momentum_operator.cpp
     include/exadg/incompressible_navier_stokes/device/immersed_obstacle_pressure_operator.cpp
     include/exadg/incompressible_navier_stokes/device/momentum_operator_convective_3d_double.cpp
     include/exadg/incompressible_navier_stokes/device/velocity_operators_3d_double.cpp
     include/exadg/incompressible_navier_stokes/device/momentum_operator_convective_3d_float.cpp
     include/exadg/incompressible_navier_stokes/device/velocity_operators_3d_float.cpp
     include/exadg/incompressible_navier_stokes/device/momentum_operator_convective_2d_double.cpp
     include/exadg/incompressible_navier_stokes/device/velocity_operators_2d_double.cpp
     include/exadg/incompressible_navier_stokes/device/momentum_operator_convective_2d_float.cpp
     include/exadg/incompressible_navier_stokes/device/velocity_operators_2d_float.cpp
     include/exadg/incompressible_navier_stokes/preconditioners/bfbt_preconditioner.cpp
     include/exadg/incompressible_navier_stokes/preconditioners/multigrid_preconditioner_momentum.cpp
     include/exadg/incompressible_navier_stokes/preconditioners/multigrid_preconditioner_projection.cpp
     include/exadg/incompressible_navier_stokes/time_integration/time_int_bdf.cpp
     include/exadg/incompressible_navier_stokes/time_integration/time_int_bdf_coupled_solver.cpp
     include/exadg/incompressible_navier_stokes/time_integration/time_int_bdf_dual_splitting.cpp
     include/exadg/incompressible_navier_stokes/time_integration/time_int_bdf_consistent_splitting.cpp
     include/exadg/incompressible_navier_stokes/time_integration/time_int_bdf_pressure_correction.cpp
     include/exadg/incompressible_navier_stokes/time_integration/driver_steady_problems.cpp
     include/exadg/incompressible_navier_stokes/postprocessor/output_generator.cpp
     include/exadg/incompressible_navier_stokes/postprocessor/pointwise_output_generator.cpp
     include/exadg/incompressible_navier_stokes/postprocessor/divergence_and_mass_error.cpp
     include/exadg/incompressible_navier_stokes/postprocessor/inflow_data_calculator.cpp
     include/exadg/incompressible_navier_stokes/postprocessor/kinetic_energy_dissipation_detailed.cpp
     include/exadg/incompressible_navier_stokes/postprocessor/line_plot_calculation.cpp
     include/exadg/incompressible_navier_stokes/postprocessor/line_plot_calculation_statistics.cpp
     include/exadg/incompressible_navier_stokes/postprocessor/line_plot_calculation_statistics_homogeneous.cpp
     include/exadg/incompressible_navier_stokes/postprocessor/mean_velocity_calculator.cpp
     include/exadg/incompressible_navier_stokes/postprocessor/flow_rate_calculator.cpp
     include/exadg/incompressible_navier_stokes/postprocessor/postprocessor.cpp
     include/exadg/incompressible_navier_stokes/driver.cpp
     include/exadg/incompressible_navier_stokes/precursor/driver.cpp
     # incompressible flow with transport
     include/exadg/incompressible_flow_with_transport/driver.cpp
     # compressible Navier-Stokes equations
     include/exadg/compressible_navier_stokes/user_interface/parameters.cpp
     include/exadg/compressible_navier_stokes/time_integration/time_int_explicit_runge_kutta.cpp
     include/exadg/compressible_navier_stokes/spatial_discretization/interface.cpp
     include/exadg/compressible_navier_stokes/postprocessor/output_generator.cpp
     include/exadg/compressible_navier_stokes/postprocessor/pointwise_output_generator.cpp
     include/exadg/compressible_navier_stokes/postprocessor/postprocessor.cpp
     include/exadg/compressible_navier_stokes/driver.cpp
     # elasticity
     include/exadg/structure/user_interface/parameters.cpp
     include/exadg/structure/material/library/st_venant_kirchhoff.cpp
     include/exadg/structure/spatial_discretization/operators/elasticity_operator_base.cpp
     include/exadg/structure/spatial_discretization/operators/linear_operator.cpp
     include/exadg/structure/spatial_discretization/operators/body_force_operator.cpp
     include/exadg/structure/spatial_discretization/operator.cpp
     include/exadg/structure/spatial_discretization/operator_consistent_splitting.cpp
     include/exadg/structure/spatial_discretization/operators/consistent_splitting_operators.cpp
     include/exadg/structure/spatial_discretization/interface.cpp
     include/exadg/structure/device/material_tangent.cpp
     include/exadg/structure/preconditioners/multigrid_preconditioner.cpp
     include/exadg/structure/preconditioners/multigrid_preconditioner_consistent_splitting.cpp
     include/exadg/structure/time_integration/driver_steady_problems.cpp
     include/exadg/structure/time_integration/driver_quasi_static_problems.cpp
     include/exadg/structure/time_integration/driver_inverse_analysis.cpp
     include/exadg/structure/time_integration/time_int_bdf_consistent_splitting.cpp
     include/exadg/structure/time_integration/time_int_gen_alpha.cpp
     include/exadg/structure/postprocessor/output_generator.cpp
     include/exadg/structure/postprocessor/postprocessor.cpp
     include/exadg/structure/driver.cpp
     # fluid-structure-interaction
     include/exadg/fluid_structure_interaction/driver.cpp
     include/exadg/fluid_structure_interaction/acceleration_schemes/partitioned_solver.cpp
     include/exadg/fluid_structure_interaction/monolithic/added_mass_dtn_operator.cpp
     include/exadg/fluid_structure_interaction/monolithic/fsi_schur_preconditioner.cpp
     include/exadg/fluid_structure_interaction/monolithic/monolithic_schur_solver.cpp
     include/exadg/fluid_structure_interaction/monolithic/pressure_structure_monolithic_solver.cpp
     # acoustic conservation equations
     include/exadg/acoustic_conservation_equations/user_interface/parameters.cpp
     include/exadg/acoustic_conservation_equations/postprocessor/pointwise_output_generator.cpp
     include/exadg/acoustic_conservation_equations/postprocessor/postprocessor.cpp
     include/exadg/acoustic_conservation_equations/postprocessor/output_generator.cpp
     include/exadg/acoustic_conservation_equations/driver.cpp
     # aero-acoustic
     include/exadg/aero_acoustic/driver.cpp
     )

SET(DEAL_II_HAVE_TESTS_DIRECTORY TRUE)

# Set the name of the project
PROJECT(exadg)

OPTION(PICKUP_TESTS "Pick up ExaDG tests." ON)
OPTION(BUILD_SHARED_LIBS "Build shared library." ON)

ADD_LIBRARY(exadg ${TARGET_SRC})

# Set the include directories
SET(EXADG_INCLUDE_DIRS ${CMAKE_SOURCE_DIR}/include ${CMAKE_SOURCE_DIR}/bundled ${CMAKE_BINARY_DIR}/include)
TARGET_INCLUDE_DIRECTORIES(exadg PUBLIC ${EXADG_INCLUDE_DIRS})

# ExaDG-Bio
# ExaDG is only allowed to include headers of ExaDG-Bio.
OPTION(EXADG_WITH_EXADG_BIO "Use ExaDG-Bio" EXADG_WITH_EXADG_BIO)
IF(${EXADG_WITH_EXADG_BIO})
    target_compile_definitions(exadg PUBLIC EXADG_WITH_EXADG_BIO=1)
    target_include_directories(exadg PUBLIC ${EXADG_BIO_INCLUDE})
ENDIF()

# FFTW
OPTION(EXADG_WITH_FFTW "Use FFTW" OFF)
IF(${EXADG_WITH_FFTW})  
    ADD_DEFINITIONS(-DEXADG_WITH_FFTW)
    INCLUDE_DIRECTORIES(${FFTW_INCLUDE})
    IF(${BUILD_SHARED_LIBS})
        FIND_LIBRARY(FFTW3 fftw3 HINTS ${FFTW_LIB})
        FIND_LIBRARY(FFTW3_MPI fftw3_mpi HINTS ${FFTW_LIB})
    ELSE()
        FIND_LIBRARY(FFTW3 libfftw3.a HINTS ${FFTW_LIB})
        FIND_LIBRARY(FFTW3_MPI libfftw3_mpi.a HINTS ${FFTW_LIB})
    ENDIF()
    MESSAGE(STATUS "Found FFTW lib at ${FFTW3}")
    MESSAGE(STATUS "Found FFTW mpi lib at ${FFTW3_MPI}")
    TARGET_LINK_FFTW(exadg)
ENDIF()

# LIKWID
OPTION(EXADG_WITH_LIKDWID "Use LIKWID" OFF)
IF(${EXADG_WITH_LIKWID})
    ADD_DEFINITIONS(-DEXADG_WITH_LIKWID)
    FIND_LIBRARY(LIKWID likwid HINTS ${LIKWID_LIB})
    MESSAGE(STATUS "Found LIKWID lib at ${LIKWID}")
    # The macro LIKWID_PERFMON is used inside Likwid, i.e., we need to pass
    # that precise macro into the Likwid machinery for compilation.
    TARGET_COMPILE_DEFINITIONS(exadg PUBLIC LIKWID_PERFMON)
    TARGET_INCLUDE_DIRECTORIES(exadg PUBLIC ${LIKWID_INCLUDE})
    TARGET_LINK_LIBRARIES(exadg ${LIKWID})
ENDIF()

# preCICE
OPTION(EXADG_WITH_PRECICE "Use preCICE" OFF})
IF(${EXADG_WITH_PRECICE})
    # the environment variable precice_DIR is searched by default
    FIND_PACKAGE(precice 2.0
      HINTS ${precice_DIR} ${PRECICE_DIR} $ENV{PRECICE_DIR}
    )
    IF(NOT ${precice_FOUND})
      MESSAGE(FATAL_ERROR "\n"
       "*** Could not locate a (sufficiently recent) version of preCICE. ***\n\n"
       "You may want to either pass a flag -Dprecice_DIR=/path/to/precice to cmake\n"
       "(where the path points to the installation prefix or the build directory)\n"
       " or set an environment variable \"precice_DIR\" that contains this path.")
    ENDIF()
    ADD_DEFINITIONS(-DEXADG_WITH_PRECICE)
    MESSAGE(STATUS "Found preCICE version ${precice_VERSION} at ${precice_DIR}")
    TARGET_LINK_LIBRARIES(exadg precice::precice)
ENDIF()

# DEBUG vs. RELEASE
ADD_CUSTOM_TARGET(debug
  COMMAND ${CMAKE_COMMAND} -DCMAKE_BUILD_TYPE=Debug ${CMAKE_SOURCE_DIR}
  COMMENT "Switch CMAKE_BUILD_TYPE to Debug\nPlease call 'make' to build the debug project"
  )

ADD_CUSTOM_TARGET(release
  COMMAND ${CMAKE_COMMAND} -DCMAKE_BUILD_TYPE=Release ${CMAKE_SOURCE_DIR}
  COMMENT "Switch CMAKE_BUILD_TYPE to Release\nPlease call 'make' to build the release project"
  )

DEAL_II_INITIALIZE_CACHED_VARIABLES()

DEAL_II_SETUP_TARGET(exadg)

# Single precision version of the sparse direct solver MUMPS
# This library is part of a PETSc installation with MUMPS, see config_petsc.sh.
IF(DEAL_II_WITH_PETSC)
  IF(TARGET dealii::interface_petsc)
    GET_TARGET_PROPERTY(PETSC_INCLUDE_DIRS dealii::interface_petsc INTERFACE_INCLUDE_DIRECTORIES)
  ENDIF()
  FIND_PATH(SMUMPS_INCLUDE_DIR smumps_c.h
    HINTS ${PETSC_INCLUDE_DIRS} ${PETSC_DIR} PATH_SUFFIXES include)
  FIND_LIBRARY(SMUMPS_LIBRARY smumps
    HINTS ${SMUMPS_INCLUDE_DIR}/../lib ${PETSC_DIR} PATH_SUFFIXES lib)
  MARK_AS_ADVANCED(SMUMPS_INCLUDE_DIR SMUMPS_LIBRARY)
  IF(SMUMPS_INCLUDE_DIR AND SMUMPS_LIBRARY)
    TARGET_COMPILE_DEFINITIONS(exadg PRIVATE EXADG_WITH_SMUMPS)
    TARGET_INCLUDE_DIRECTORIES(exadg PRIVATE ${SMUMPS_INCLUDE_DIR})
    TARGET_LINK_LIBRARIES(exadg ${SMUMPS_LIBRARY})
    MESSAGE(STATUS "Found MUMPS in single precision at ${SMUMPS_LIBRARY}")
  ENDIF()
ENDIF()

# GPU
# Solvers on the GPU and their tests require that deal.II, i.e. Kokkos, is compiled for a GPU.
EXADG_CHECK_DEAL_II_GPU_SUPPORT(EXADG_DEAL_II_HAS_GPU_SUPPORT)
OPTION(EXADG_WITH_GPU "Allow to run solvers on the GPU" ${EXADG_DEAL_II_HAS_GPU_SUPPORT})
IF(${EXADG_WITH_GPU})
    IF(NOT ${EXADG_DEAL_II_HAS_GPU_SUPPORT})
      MESSAGE(FATAL_ERROR "\n"
        "*** EXADG_WITH_GPU=ON requires a deal.II installation with GPU support. ***\n\n"
        "Kokkos used by deal.II is not compiled for a GPU, see scripts/README.md.")
    ENDIF()
    TARGET_COMPILE_DEFINITIONS(exadg PUBLIC EXADG_WITH_GPU)
ENDIF()
MESSAGE(STATUS "EXADG_WITH_GPU: ${EXADG_WITH_GPU}")

# Tests of the GPU version: tests/gpu, the other tests that run on the GPU, and a small
# selection of tests on the CPU, since the GPU version uses another compiler. The restart
# tests run the solvers of all modules. All other tests are covered by the CPU version.
OPTION(PICKUP_ALL_TESTS "Pick up all tests on the CPU also in the GPU version." OFF)
IF(${EXADG_WITH_GPU} AND NOT ${PICKUP_ALL_TESTS} AND "${TEST_PICKUP_REGEX}" STREQUAL "")
  STRING(CONCAT TEST_PICKUP_REGEX
    "^gpu/|^restart/"
    "|^operators/(portable_cell_operator|fused_operations|mixed_mesh_operators)$"
    "|^solvers_and_preconditioners/(poisson_device_solver|krylov_solver_mixed_precision)$"
    "|^solvers_and_preconditioners/portable_patch_preconditioner$"
    "|^solvers_and_preconditioners/vertex_patch_multigrid_smoothers$")
ENDIF()

# Precompiled headers: the deal.II headers that ExaDG includes frequently are
# parsed once instead of in every source file. The executables reuse them, see
# EXADG_PICKUP_EXE(), which requires the same compile flags. Hence, the
# executables are compiled with -fPIC like the library and the library does not
# define exadg_EXPORTS, which is not used.
OPTION(EXADG_WITH_PRECOMPILED_HEADERS "Precompile frequently used deal.II headers." ON)
IF(${EXADG_WITH_PRECOMPILED_HEADERS})
  SET(EXADG_PRECOMPILED_HEADERS
      <deal.II/base/aligned_vector.h>
      <deal.II/base/conditional_ostream.h>
      <deal.II/base/exceptions.h>
      <deal.II/base/function.h>
      <deal.II/base/mpi.h>
      <deal.II/base/mpi_remote_point_evaluation.h>
      <deal.II/base/parameter_handler.h>
      <deal.II/base/patterns.h>
      <deal.II/base/point.h>
      <deal.II/base/quadrature_lib.h>
      <deal.II/base/tensor.h>
      <deal.II/base/timer.h>
      <deal.II/base/types.h>
      <deal.II/base/utilities.h>
      <deal.II/base/vectorization.h>
      <deal.II/distributed/fully_distributed_tria.h>
      <deal.II/distributed/tria_base.h>
      <deal.II/distributed/tria.h>
      <deal.II/dofs/dof_handler.h>
      <deal.II/dofs/dof_tools.h>
      <deal.II/fe/fe_dgq.h>
      <deal.II/fe/fe.h>
      <deal.II/fe/fe_q.h>
      <deal.II/fe/fe_simplex_p.h>
      <deal.II/fe/fe_system.h>
      <deal.II/fe/fe_values.h>
      <deal.II/fe/mapping_fe.h>
      <deal.II/fe/mapping.h>
      <deal.II/fe/mapping_q_generic.h>
      <deal.II/fe/mapping_q.h>
      <deal.II/grid/grid_generator.h>
      <deal.II/grid/grid_tools.h>
      <deal.II/grid/manifold_lib.h>
      <deal.II/grid/tria_description.h>
      <deal.II/grid/tria.h>
      <deal.II/lac/affine_constraints.h>
      <deal.II/lac/full_matrix.h>
      <deal.II/lac/la_parallel_block_vector.h>
      <deal.II/lac/la_parallel_vector.h>
      <deal.II/lac/petsc_precondition.h>
      <deal.II/lac/petsc_sparse_matrix.h>
      <deal.II/lac/petsc_vector.h>
      <deal.II/lac/precondition.h>
      <deal.II/lac/solver_cg.h>
      <deal.II/lac/solver_control.h>
      <deal.II/lac/solver_gmres.h>
      <deal.II/lac/trilinos_precondition.h>
      <deal.II/lac/trilinos_sparse_matrix.h>
      <deal.II/lac/vector.h>
      <deal.II/matrix_free/fe_evaluation.h>
      <deal.II/matrix_free/fe_point_evaluation.h>
      <deal.II/matrix_free/matrix_free.h>
      <deal.II/matrix_free/operators.h>
      <deal.II/multigrid/mg_constrained_dofs.h>
      <deal.II/multigrid/mg_tools.h>
      <deal.II/multigrid/mg_transfer_global_coarsening.h>
      <deal.II/numerics/data_out.h>
      <deal.II/numerics/solution_transfer.h>
      <deal.II/numerics/vector_tools_constraints.h>
      <deal.II/numerics/vector_tools.h>
      <deal.II/numerics/vector_tools_mean_value.h>
      <deal.II/particles/data_out.h>
      <deal.II/particles/particle_handler.h>
      )
  TARGET_PRECOMPILE_HEADERS(exadg PRIVATE ${EXADG_PRECOMPILED_HEADERS})
  SET_TARGET_PROPERTIES(exadg PROPERTIES DEFINE_SYMBOL "")
ENDIF()

# The tests compare their output with numdiff, see
# cmake/scripts/numdiff_with_tolerance_rules.sh.in for the tolerances of
# numbers that depend on round-off.
IF(${PICKUP_TESTS})
  FIND_PROGRAM(EXADG_NUMDIFF_EXECUTABLE NAMES numdiff
    HINTS ${NUMDIFF_DIR} $ENV{NUMDIFF_DIR} PATH_SUFFIXES bin)
  MARK_AS_ADVANCED(EXADG_NUMDIFF_EXECUTABLE)
  IF(EXADG_NUMDIFF_EXECUTABLE)
    CONFIGURE_FILE(${CMAKE_SOURCE_DIR}/cmake/scripts/numdiff_with_tolerance_rules.sh.in
      ${CMAKE_BINARY_DIR}/CMakeFiles/numdiff_with_tolerance_rules.sh @ONLY)
    FILE(COPY ${CMAKE_BINARY_DIR}/CMakeFiles/numdiff_with_tolerance_rules.sh
      DESTINATION ${CMAKE_BINARY_DIR}
      FILE_PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE GROUP_READ GROUP_EXECUTE
      WORLD_READ WORLD_EXECUTE)
    SET(NUMDIFF_EXECUTABLE ${CMAKE_BINARY_DIR}/numdiff_with_tolerance_rules.sh
      CACHE FILEPATH "numdiff with tolerance rules" FORCE)
  ENDIF()
ENDIF()

ENABLE_TESTING()

ADD_SUBDIRECTORY(applications)
ADD_SUBDIRECTORY(prototypes)
ADD_SUBDIRECTORY(tests)

ADD_SUBDIRECTORY(doc/doxygen)

####################################################
# Export EXADG for easy interfacing: After a FIND_PACKAGE call in CMake you will have access to
# EXADG_CMAKE_DIR, EXADG_INCLUDE_DIRS and EXADG_VERSION (which might be helpful in the future
# once EXADG has a version number).

INCLUDE(CMakePackageConfigHelpers)
SET(EXADG_MACRO_DIR ${CMAKE_SOURCE_DIR}/cmake/macros)

# EXADGConfig.cmake.in serves as a template. Running CMake will create EXADGConfig.cmake and
# EXADGTargets.cmake from it in the build folder. These files are needed to use the
# FIND_PACKAGE command in other projects.
CONFIGURE_PACKAGE_CONFIG_FILE(EXADGConfig.cmake.in EXADGConfig.cmake
  INSTALL_DESTINATION .
  PATH_VARS 
  EXADG_INCLUDE_DIRS
  EXADG_MACRO_DIR
  )

# Within EXADGConfig.cmake we provide the options of the current build.
# This is done by including the file EXADGOptions.cmake in which the options are stored.
CONFIGURE_FILE(EXADGOptions.cmake.in EXADGOptions.cmake @ONLY)

EXPORT(TARGETS
  exadg
  NAMESPACE EXADG::
  FILE EXADGTargets.cmake
  )

SET(CMAKE_EXPORT_PACKAGE_REGISTRY ON)

EXPORT(PACKAGE EXADG)

# To link against EXADG use:
# FIND_PACKAGE(EXADG REQUIRED HINTS ${EXADG_DIR})
# TARGET_LINK_LIBRARIES(<target_which_links_to_exadg> EXADG::exadg)
# To create an executable use:
# EXADG_PICKUP_EXE(<file> <target> <targetname>)

