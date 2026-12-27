# Programs of run.sh: applications of ExaDG with the patches in `patches`, linked to an existing
# release build of ExaDG.
cmake_minimum_required(VERSION 3.13)
file(STRINGS ${EXADG_BUILD}/CMakeCache.txt DEAL_II_ENTRY REGEX "^DEAL_II_DIR:")
string(REGEX REPLACE "^[^=]*=" "" DEAL_II_DIR "${DEAL_II_ENTRY}")
find_package(deal.II REQUIRED HINTS ${DEAL_II_DIR})
deal_ii_initialize_cached_variables()
project(performance)

file(STRINGS ${EXADG_BUILD}/CMakeCache.txt WITH_GPU REGEX "^EXADG_WITH_GPU:.*=ON$")
if(WITH_GPU)
  add_compile_definitions(EXADG_WITH_GPU)
endif()

set(EXADG ${CMAKE_SOURCE_DIR}/..)
foreach(application structure/bar incompressible_navier_stokes/taylor_green_vortex
                    fluid_structure_interaction/pressure_wave)
  get_filename_component(name ${application} NAME)
  set(folder ${CMAKE_BINARY_DIR}/source/${name})
  file(COPY ${EXADG}/applications/${application}/ DESTINATION ${folder})
  execute_process(COMMAND patch -s -p1 -i ${CMAKE_SOURCE_DIR}/patches/${name}.patch
                  WORKING_DIRECTORY ${folder} RESULT_VARIABLE result)
  if(result)
    message(FATAL_ERROR "The patch ${name}.patch does not fit to the application anymore.")
  endif()
  add_executable(${name} ${folder}/solver.cpp)
  deal_ii_setup_target(${name})
  target_include_directories(${name} PRIVATE ${EXADG_BUILD}/include ${EXADG}/include ${EXADG}/bundled)
  target_link_libraries(${name} ${EXADG_BUILD}/libexadg.so)
endforeach()
