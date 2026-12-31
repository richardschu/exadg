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

#ifndef EXADG_SOLVERS_AND_PRECONDITIONERS_MULTIGRID_MULTIGRID_PRECONDITIONER_BASE_H_
#define EXADG_SOLVERS_AND_PRECONDITIONERS_MULTIGRID_MULTIGRID_PRECONDITIONER_BASE_H_

// deal.II
#include <deal.II/base/mg_level_object.h>
#include <deal.II/distributed/tria.h>
#include <deal.II/fe/mapping.h>
#include <deal.II/multigrid/mg_constrained_dofs.h>

// ExaDG
#include <exadg/grid/grid.h>
#include <exadg/matrix_free/matrix_free_data.h>
#include <exadg/operators/multigrid_operator_base.h>
#include <exadg/solvers_and_preconditioners/multigrid/coarse_grid_solvers.h>
#include <exadg/solvers_and_preconditioners/multigrid/levels_hybrid_multigrid.h>
#include <exadg/solvers_and_preconditioners/multigrid/multigrid_parameters.h>
#include <exadg/solvers_and_preconditioners/multigrid/smoothers/smoother_base.h>
#include <exadg/solvers_and_preconditioners/multigrid/transfer.h>
#include <exadg/solvers_and_preconditioners/preconditioners/preconditioner_base.h>
#include <exadg/utilities/device.h>

// forward declarations
namespace ExaDG
{
template<typename VectorType, typename Operator, typename Smoother>
class MultigridAlgorithm;

template<int dim, typename Number>
class MappingDoFVector;

namespace Portable
{
template<typename Number>
class OperatorBase;

template<int dim, typename Number>
class Multigrid;
} // namespace Portable
} // namespace ExaDG

namespace dealii
{
template<typename VectorType>
class MGCoarseGridBase;
}

namespace ExaDG
{
template<int dim, typename Number, typename MultigridNumber_ = MultigridNumberType<Number>>
class MultigridPreconditionerBase : public PreconditionerBase<Number>
{
public:
  typedef MultigridNumber_ MultigridNumber;

protected:
  typedef std::map<dealii::types::boundary_id, std::shared_ptr<dealii::Function<dim>>> Map_DBC;
  typedef std::map<dealii::types::boundary_id, dealii::ComponentMask> Map_DBC_ComponentMask;

  typedef std::vector<
    dealii::GridTools::PeriodicFacePair<typename dealii::Triangulation<dim>::cell_iterator>>
    PeriodicFacePairs;

  typedef dealii::LinearAlgebra::distributed::Vector<Number>          VectorType;
  typedef dealii::LinearAlgebra::distributed::Vector<MultigridNumber> VectorTypeMG;
  typedef Portable::VectorDevice<MultigridNumber>                     VectorTypeDevice;

private:
  typedef MultigridOperatorBase<dim, MultigridNumber> Operator;

  typedef std::vector<std::pair<unsigned int, unsigned int>> Levels;

  typedef SmootherBase<VectorTypeMG> Smoother;

public:
  /*
   * Constructor.
   */
  MultigridPreconditionerBase(MPI_Comm const & comm);

  /*
   * Destructor.
   */
  virtual ~MultigridPreconditionerBase()
  {
  }

  /*
   * Selects the device that applies the multigrid V-cycle, to be called before initialize(). With
   * Device::GPU, the operators, smoothers and transfers run on the GPU, whereas the setup, the
   * restriction of the linearization, the levels with few unknowns, and the coarse grid solver
   * remain on the CPU.
   */
  void
  set_device(Device const device_in)
  {
    device = device_in;
  }

  /*
   * Initialization function.
   */
  void
  initialize(MultigridData const &                                 data,
             std::shared_ptr<Grid<dim> const>                      grid,
             std::shared_ptr<MultigridMappings<dim, Number>> const multigrid_mappings,
             dealii::FiniteElement<dim> const &                    fe,
             bool const                                            operator_is_singular,
             Map_DBC const &                                       dirichlet_bc,
             Map_DBC_ComponentMask const &                         dirichlet_bc_component_mask,
             bool const                                            initialize_preconditioners);

  /*
   * Update of multigrid preconditioner including operators, smoothers, etc. (e.g. for problems
   * with time-dependent coefficients).
   */
  void
  update() override;

  /*
   * This function applies the multigrid preconditioner dst = P^{-1} src.
   */
  void
  vmult(VectorType & dst, VectorType const & src) const override;

  bool
  is_implemented_on_device() const override
  {
    return device == Device::GPU;
  }

  void
  vmult_device(Portable::VectorDevice<Number> &       dst,
               Portable::VectorDevice<Number> const & src) const override;

  /*
   * Use multigrid as a solver.
   */
  unsigned int
  solve(VectorType & dst, VectorType const & src) const;

  /*
   * This function applies the smoother on the fine level as a means to test the
   * multigrid ingredients.
   */
  virtual void
  apply_smoother_on_fine_level(VectorTypeMG & dst, VectorTypeMG const & src) const;

  std::shared_ptr<TimerTree>
  get_timings() const override;

  MultigridDiagnosticInfo
  get_multigrid_diagnostic_info() const override;

  void
  print_level_timings(dealii::ConditionalOStream const & pcout) const;

protected:
  /*
   * Initialization of mapping depending on multigrid transfer type. Note that the mapping needs to
   * be re-initialized if the domain changes over time.
   */
  void
  initialize_mapping();

  /*
   * This function initializes the matrix-free objects for all multigrid levels.
   */
  virtual void
  initialize_matrix_free_objects();

  /*
   * This function updates the matrix-free objects for all multigrid levels, which
   * is necessary if the domain changes over time.
   */
  void
  update_matrix_free_objects();

  /**
   * This function updates the smoother for all smoothing levels.
   * The prerequisite to call this function is that the multigrid operators have been updated. The
   * operators on the device do not copy the geometry again if it has not changed.
   */
  void
  update_smoothers(bool const geometry_has_changed = true);

  /**
   * This function updates the coarse-grid solver.
   * The prerequisite to call this function is that the coarse-grid operator has been updated.
   */
  void
  update_coarse_solver();

  /*
   * Dof-handlers and constraints.
   */
  virtual void
  initialize_dof_handler_and_constraints(bool                          is_singular,
                                         unsigned int const            n_components,
                                         Map_DBC const &               dirichlet_bc,
                                         Map_DBC_ComponentMask const & dirichlet_bc_component_mask);

  void
  do_initialize_dof_handler_and_constraints(
    bool                          is_singular,
    unsigned int const            n_components,
    Map_DBC const &               dirichlet_bc,
    Map_DBC_ComponentMask const & dirichlet_bc_component_mask,
    dealii::MGLevelObject<std::shared_ptr<dealii::DoFHandler<dim> const>> & dofhandlers,
    dealii::MGLevelObject<std::shared_ptr<dealii::AffineConstraints<MultigridNumber>>> &
      constraints);

  /*
   * Fills the constraints of level `l` in the global-coarsening branch:
   * hanging nodes, periodicity, Dirichlet and zero normal constraints, the
   * latter with the normal vectors of `mapping_normal`.
   */
  void
  fill_level_constraints(dealii::AffineConstraints<MultigridNumber> & affine_constraints,
                         unsigned int const                           l,
                         dealii::DoFHandler<dim> const &              dof_handler,
                         bool const                                   is_singular,
                         Map_DBC const &                              dirichlet_bc,
                         Map_DBC_ComponentMask const &                dirichlet_bc_component_mask,
                         dealii::Mapping<dim> const &                 mapping_normal) const;

  /*
   * Transfer operators.
   */
  virtual void
  initialize_transfer_operators();

  virtual MultigridTransferBase<VectorTypeMG> const &
  get_multigrid_transfer() const;

  /*
   * Updates the operators and the transfer on the GPU (if used) after the
   * constraints of the levels have changed.
   */
  void
  reinit_constraints_device();

  std::shared_ptr<Smoother>
  get_smoother_ptr(unsigned int const level) const
  {
    // the finest levels have no smoother on the CPU if they run on the device
    return (level >= smoothers.min_level() and level <= smoothers.max_level()) ? smoothers[level] :
                                                                                 nullptr;
  }

  void
  do_initialize_transfer_operators(
    std::shared_ptr<MultigridTransfer<dim, MultigridNumber, VectorTypeMG>> & transfers,
    unsigned int const                                                       dof_index);

  /**
   * Returns the number of levels.
   *
   * The number of levels includes the coarse level and the finer smoothing levels, i.e.
   * n_levels = 1 if the multigrid preconditioner is a coarse-grid solve on the coarse level only.
   */
  unsigned int
  get_number_of_levels() const;

  /**
   * This is a generic function allowing to loop over all multigrid levels (including the coarsest
   * level). The operation to be performed on each level is passed as a lambda with argument level.
   */
  void
  for_all_levels(std::function<void(unsigned int const)> const & function_on_level)
  {
    for(unsigned int level = 0; level < this->get_number_of_levels(); ++level)
      function_on_level(level);
  }

  /**
   * This is a generic function allowing to successively transfer information from the fine level to
   * all coarser multigrid levels. The operation to be performed for a transfer between two
   * successive levels is passed as a lambda with fine_level as the first argument and coarse_level
   * as the second argument.
   */
  void
  transfer_from_fine_to_coarse_levels(
    std::function<void(unsigned int const, unsigned int const)> const & levelwise_transfer)
  {
    for(unsigned int fine_level = this->get_number_of_levels() - 1; fine_level > 0; --fine_level)
      levelwise_transfer(fine_level, fine_level - 1);
  }

  /*
   * Returns the correct mapping depending on the multigrid transfer type and the current h-level.
   */
  dealii::Mapping<dim> const &
  get_mapping(unsigned int const h_level) const;

  std::shared_ptr<dealii::Mapping<dim> const>
  get_mapping_ptr(unsigned int const level) const;

  // Pointer to grid class.
  std::shared_ptr<Grid<dim> const> grid;

  // Boundary IDs with zero normal component of a vector-valued solution
  // (continuous Galerkin only), to be set by derived classes before
  // initialize(). Only the global-coarsening branch supports these
  // constraints, see do_initialize_dof_handler_and_constraints().
  std::set<dealii::types::boundary_id> dirichlet_normal_bc;

  // H(div) conforming elements (FE_RaviartThomasNodal, FE_SimplexBDM) on all
  // levels. The degrees of freedom on Dirichlet boundaries, which describe the
  // normal component, are constrained to zero.
  bool is_hdiv = false;

  std::shared_ptr<MultigridMappings<dim, Number>> multigrid_mappings;

  // Retain ownership of the coarse triangulations referenced by `dof_handlers`
  // so that regenerating `grid->coarse_triangulations` during AMR never
  // destroys a coarse triangulation before `dof_handlers` is destroyed.
  std::vector<std::shared_ptr<dealii::Triangulation<dim> const>> retained_coarse_triangulations;

  dealii::MGLevelObject<std::shared_ptr<dealii::DoFHandler<dim> const>>              dof_handlers;
  dealii::MGLevelObject<std::shared_ptr<dealii::AffineConstraints<MultigridNumber>>> constraints;

  dealii::MGLevelObject<std::shared_ptr<MatrixFreeData<dim, MultigridNumber>>>
    matrix_free_data_objects;
  dealii::MGLevelObject<std::shared_ptr<dealii::MatrixFree<dim, MultigridNumber>>>
    matrix_free_objects;

  dealii::MGLevelObject<std::shared_ptr<Operator>> operators;

  std::shared_ptr<MultigridTransfer<dim, MultigridNumber, VectorTypeMG>> transfers;

  std::vector<MGLevelInfo> level_info;

  std::vector<unsigned int> dof_renumbering;

  /**
   * Returns the number of h-levels.
   */
  unsigned int
  get_number_of_h_levels() const;

  /*
   * Initialization of actual multigrid algorithm.
   */
  virtual void
  initialize_multigrid_algorithm();

private:
  /**
   * Initializes multigrid levels according to coarsening strategy (h-/p-/hp-/ph-MG).
   */
  void
  initialize_levels(unsigned int const degree, bool const is_dg);

  /*
   * Data structures needed for matrix-free operator evaluation.
   */
  virtual void
  fill_matrix_free_data(MatrixFreeData<dim, MultigridNumber> & matrix_free_data,
                        unsigned int const                     level,
                        unsigned int const                     h_level) = 0;

  /*
   * Initializes the multigrid operators for all multigrid levels.
   */
  void
  initialize_operators(bool const assemble_matrix);

  /*
   * This function initializes an operator for a specified level. It needs to be implemented by
   * derived classes. The parameter `use_matrix_based_operator_level` describes whether a
   * matrix-based implementation is used on a given level. The parameter `assemble_matrix` describes
   * whether the matrix should be assembled during `initialize_operator()`. This parameter only has
   * an effect if `use_matrix_based_operator_level = true`. Note that you have to make sure that the
   * parameter `use_matrix_based_operator_level` is passed correctly to the underlying PDE operator
   * when implementing the function `initialize_operator()` in derived classes.
   */
  virtual std::shared_ptr<Operator>
  initialize_operator(unsigned int const level,
                      bool const         use_matrix_based_operator_level,
                      bool const         assemble_matrix);

  /*
   * Smoother.
   */
  void
  initialize_smoothers(bool const initialize_preconditioner);

  /*
   * Operator of a multigrid level on the device, has to be implemented by derived classes that
   * support Device::GPU.
   */
  virtual std::shared_ptr<Portable::OperatorBase<MultigridNumber>>
  initialize_operator_device(unsigned int const level);

  /*
   * May be overridden to modify the multigrid transfer on the device, where a
   * null pointer means that `transfer` is used.
   */
  virtual std::shared_ptr<MultigridTransferBase<VectorTypeDevice>>
  create_corrected_transfer_device(
    std::shared_ptr<MultigridTransferBase<VectorTypeDevice>> const & transfer,
    dealii::MGLevelObject<std::shared_ptr<Portable::OperatorBase<MultigridNumber>>> const &
                                                                                   operators,
    dealii::MGLevelObject<std::shared_ptr<SmootherBase<VectorTypeDevice>>> const & smoothers) const;

  void
  initialize_multigrid_device(bool const initialize_preconditioners);

  void
  initialize_smoother(Operator & matrix, unsigned int level, bool const initialize_preconditioner);

  /*
   * Coarse grid solver.
   */
  void
  initialize_coarse_solver(bool const operator_is_singular, bool const initialize_preconditioners);

  MPI_Comm const mpi_comm;

  MultigridData data;

  // TODO try to avoid this private member variable by extracting this information from level_info
  // when needed.
  std::vector<MGDoFHandlerIdentifier> p_levels;

  dealii::MGLevelObject<std::shared_ptr<Smoother>> smoothers;

  std::shared_ptr<CoarseGridSolverBase<Operator>> coarse_grid_solver;

  std::shared_ptr<MultigridAlgorithm<VectorTypeMG, Operator, Smoother>> multigrid_algorithm;

  Device device = Device::CPU;

  // Device::GPU: the levels up to this one run on the CPU, see
  // `MultigridData::min_unknowns_device`. They are the coarse grid problem of the multigrid
  // algorithm on the GPU.
  unsigned int finest_level_host = 0;

  // operators of the levels in the V-cycle on the CPU
  dealii::MGLevelObject<std::shared_ptr<Operator>> operators_host;

  // V-cycle on the CPU for the coarser levels if there is more than one of them
  std::shared_ptr<Portable::CoarseGridSolverInterface<MultigridNumber>> v_cycle_host;

  std::shared_ptr<Portable::Multigrid<dim, MultigridNumber>> multigrid_device;
};

} // namespace ExaDG

#endif /* EXADG_SOLVERS_AND_PRECONDITIONERS_MULTIGRID_MULTIGRID_PRECONDITIONER_BASE_H_ */
