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

// deal.II
#include <deal.II/dofs/dof_renumbering.h>
#include <deal.II/fe/fe_dgq.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_simplex_p.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/grid/grid_tools.h>
#include <deal.II/numerics/vector_tools.h>
#include <deal.II/numerics/vector_tools_constraints.h>

// ExaDG
#include <exadg/grid/grid_utilities.h>
#include <exadg/grid/mapping_dof_vector.h>
#include <exadg/grid/mapping_mixed.h>
#include <exadg/matrix_free/categorization.h>
#include <exadg/operators/finite_element.h>
#include <exadg/solvers_and_preconditioners/multigrid/constraints.h>
#include <exadg/solvers_and_preconditioners/multigrid/multigrid_algorithm.h>
#include <exadg/solvers_and_preconditioners/multigrid/multigrid_preconditioner_base.h>
#include <exadg/solvers_and_preconditioners/multigrid/smoothers/cg_smoother.h>
#include <exadg/solvers_and_preconditioners/multigrid/smoothers/chebyshev_smoother.h>
#include <exadg/solvers_and_preconditioners/multigrid/smoothers/gmres_smoother.h>
#include <exadg/solvers_and_preconditioners/multigrid/smoothers/jacobi_smoother.h>
#include <exadg/solvers_and_preconditioners/multigrid/transfer.h>
#include <exadg/solvers_and_preconditioners/portable/multigrid.h>
#include <exadg/solvers_and_preconditioners/utilities/compute_eigenvalues.h>
#include <exadg/utilities/mpi.h>
#include <exadg/utilities/profiler.h>

namespace ExaDG
{
namespace
{
/*
 * Multigrid V-cycle on the CPU as coarse grid solver of the multigrid algorithm on the GPU.
 */
template<typename Number, typename Algorithm>
class CoarseGridVCycle : public Portable::CoarseGridSolverInterface<Number>
{
public:
  CoarseGridVCycle(Algorithm const & multigrid_algorithm) : multigrid_algorithm(multigrid_algorithm)
  {
  }

  void
  operator()(unsigned int const,
             Portable::VectorHost<Number> &       dst,
             Portable::VectorHost<Number> const & src) const final
  {
    multigrid_algorithm.vmult(dst, src);
  }

private:
  Algorithm const & multigrid_algorithm;
};
} // namespace

template<int dim, typename Number, typename MultigridNumber>
MultigridPreconditionerBase<dim, Number, MultigridNumber>::MultigridPreconditionerBase(
  MPI_Comm const & comm)
  : mpi_comm(comm)
{
}

template<int dim, typename Number, typename MultigridNumber>
void
MultigridPreconditionerBase<dim, Number, MultigridNumber>::initialize(
  MultigridData const &                                 data,
  std::shared_ptr<Grid<dim> const>                      grid,
  std::shared_ptr<MultigridMappings<dim, Number>> const multigrid_mappings,
  dealii::FiniteElement<dim> const &                    fe,
  bool const                                            operator_is_singular,
  Map_DBC const &                                       dirichlet_bc,
  Map_DBC_ComponentMask const &                         dirichlet_bc_component_mask,
  bool const                                            initialize_preconditioners)
{
  this->data = data;

  this->grid = grid;

  this->retained_coarse_triangulations = grid->coarse_triangulations;

  this->multigrid_mappings = multigrid_mappings;

  bool const is_dg = (fe.dofs_per_vertex == 0);

  is_hdiv = (fe.conforming_space == dealii::FiniteElementData<dim>::Hdiv);
  AssertThrow(not(is_hdiv) or not(data.involves_c_transfer()),
              dealii::ExcMessage("Multigrid with c-transfer is not available for H(div) "
                                 "conforming elements."));

  this->initialize_levels(fe.degree, is_dg);

  this->initialize_mapping();

  this->initialize_dof_handler_and_constraints(operator_is_singular,
                                               fe.n_components(),
                                               dirichlet_bc,
                                               dirichlet_bc_component_mask);

  this->initialize_matrix_free_objects();

  this->initialize_transfer_operators();

  this->initialize_operators(initialize_preconditioners);

  finest_level_host = get_number_of_levels() - 1;
  if(device == Device::GPU)
  {
    while(finest_level_host > 0 and
          (finest_level_host == get_number_of_levels() - 1 or
           dof_handlers[finest_level_host]->n_dofs() >= data.min_unknowns_device))
      --finest_level_host;
  }

  this->initialize_smoothers(initialize_preconditioners);

  this->initialize_coarse_solver(operator_is_singular, initialize_preconditioners);

  this->initialize_multigrid_algorithm();

  if(device == Device::GPU)
    this->initialize_multigrid_device(initialize_preconditioners);
}

template<int dim, typename Number, typename MultigridNumber>
void
MultigridPreconditionerBase<dim, Number, MultigridNumber>::initialize_levels(
  unsigned int const degree,
  bool const         is_dg)
{
  /*
   *
   * example: h_levels = [0 1 2], p_levels = [1 3 7]
   *
   * p-MG:
   * levels  h_levels  p_levels
   * 2       2         7
   * 1       2         3
   * 0       2         1
   *
   * ph-MG:
   * levels  h_levels  p_levels
   * 4       2         7
   * 3       2         3
   * 2       2         1
   * 1       1         1
   * 0       0         1
   *
   * h-MG:
   * levels  h_levels  p_levels
   * 2       2         7
   * 1       1         7
   * 0       0         7
   *
   * hp-MG:
   * levels  h_levels  p_levels
   * 4       2         7
   * 3       1         7
   * 2       0         7
   * 1       0         3
   * 0       0         1
   *
   */

  MultigridType const mg_type = data.type;

  std::vector<unsigned int> h_levels;
  std::vector<unsigned int> dealii_tria_levels;


  // setup h-levels

  // In case only a single h-level exists
  if(not(data.involves_h_transfer()) or (grid->triangulation->n_global_levels() == 1))
  {
    h_levels.push_back(0);
    // the only h-level that exists is an active level
    dealii_tria_levels.push_back(dealii::numbers::invalid_unsigned_int);
  }
  else // involves_h_transfer == true and n_global_levels() > 1
  {
    // In case we have a separate Triangulation object for each h-level
    if(grid->coarse_triangulations.size() > 0)
    {
      for(unsigned int h = 0; h < grid->coarse_triangulations.size() + 1; h++)
      {
        h_levels.push_back(h);
        dealii_tria_levels.push_back(dealii::numbers::invalid_unsigned_int);
      }
    }
    else
    {
      for(unsigned int h = 0; h < grid->triangulation->n_global_levels(); h++)
      {
        h_levels.push_back(h);
        dealii_tria_levels.push_back(h);
      }
    }
  }


  // setup p-levels
  if(mg_type == MultigridType::hMG)
  {
    p_levels.push_back({degree, is_dg});
  }
  else if(mg_type == MultigridType::cMG or mg_type == MultigridType::chMG or
          mg_type == MultigridType::hcMG)
  {
    p_levels.push_back({degree, false});
    p_levels.push_back({degree, is_dg});
  }
  else // p-MG is involved with high- and low-order elements
  {
    AssertThrow(data.coarse_degree >= 1,
                dealii::ExcMessage("MultigridData::coarse_degree must be at least 1."));
    unsigned int const min_degree = std::min(degree, data.coarse_degree);

    unsigned int p = degree;

    bool discontinuous = is_dg;

    // c-transfer before p-coarsening
    if(is_dg)
    {
      if(mg_type == MultigridType::cpMG or mg_type == MultigridType::hcpMG or
         mg_type == MultigridType::chpMG or mg_type == MultigridType::cphMG)
      {
        p_levels.push_back({p, discontinuous});
        discontinuous = false;
      }
    }

    do
    {
      p_levels.push_back({p, discontinuous});
      switch(data.p_sequence)
      {
          // clang-format off
        case PSequenceType::GoToOne:            p = min_degree;                                                           break;
        case PSequenceType::DecreaseByOne:      p = std::max(p-1, min_degree);                                            break;
        case PSequenceType::Bisect:             p = std::max(p/2, min_degree);                                            break;
        case PSequenceType::BisectConservative: p = std::max((p+1)/2, min_degree);                                        break;
        case PSequenceType::Manual:             p = std::max((degree==3 and p==3) ? 2u : std::max(degree/2, 1u), min_degree); break;
        default:
          AssertThrow(false, dealii::ExcMessage("No valid p-sequence selected!"));
          // clang-format on
      }
    } while(p != p_levels.back().degree);

    // c-transfer after p-coarsening
    if(is_dg)
    {
      if(mg_type == MultigridType::pcMG or mg_type == MultigridType::hpcMG or
         mg_type == MultigridType::phcMG or mg_type == MultigridType::pchMG)
      {
        p_levels.push_back({p, false});
      }
    }

    // sort p levels from coarse to fine
    std::reverse(std::begin(p_levels), std::end(p_levels));
  }

  // setup global-levels from coarse to fine and inserting via push_back
  if(mg_type == MultigridType::hMG)
  {
    for(unsigned int h = 0; h < h_levels.size(); h++)
      level_info.push_back({h_levels[h], dealii_tria_levels[h], p_levels.front()});
  }
  else if(mg_type == MultigridType::cMG)
  {
    level_info.push_back({h_levels.back(), dealii_tria_levels.back(), p_levels.front()});
    level_info.push_back({h_levels.back(), dealii_tria_levels.back(), p_levels.back()});
  }
  else if(mg_type == MultigridType::chMG)
  {
    for(unsigned int h = 0; h < h_levels.size(); h++)
      level_info.push_back({h_levels[h], dealii_tria_levels[h], p_levels.front()});

    level_info.push_back({h_levels.back(), dealii_tria_levels.back(), p_levels.back()});
  }
  else if(mg_type == MultigridType::hcMG)
  {
    level_info.push_back({h_levels.front(), dealii_tria_levels.front(), p_levels.front()});

    for(unsigned int h = 0; h < h_levels.size(); h++)
      level_info.push_back({h_levels[h], dealii_tria_levels[h], p_levels.back()});
  }
  else if(mg_type == MultigridType::pMG or mg_type == MultigridType::pcMG or
          mg_type == MultigridType::cpMG)
  {
    for(unsigned int p = 0; p < p_levels.size(); p++)
      level_info.push_back({h_levels.front(), dealii_tria_levels.front(), p_levels[p]});
  }
  else if(mg_type == MultigridType::phMG or mg_type == MultigridType::cphMG or
          mg_type == MultigridType::pchMG)
  {
    for(unsigned int h = 0; h < h_levels.size() - 1; h++)
      level_info.push_back({h_levels[h], dealii_tria_levels[h], p_levels.front()});

    for(auto p : p_levels)
      level_info.push_back({h_levels.back(), dealii_tria_levels.back(), p});
  }
  else if(mg_type == MultigridType::hpMG or mg_type == MultigridType::hcpMG or
          mg_type == MultigridType::hpcMG)
  {
    for(unsigned int p = 0; p < p_levels.size() - 1; p++)
      level_info.push_back({h_levels.front(), dealii_tria_levels.front(), p_levels[p]});

    for(unsigned int h = 0; h < h_levels.size(); h++)
      level_info.push_back({h_levels[h], dealii_tria_levels[h], p_levels.back()});
  }
  else if(mg_type == MultigridType::phcMG)
  {
    level_info.push_back({h_levels.front(), dealii_tria_levels.front(), p_levels.front()});

    std::vector<MGDoFHandlerIdentifier>::iterator it = p_levels.begin();
    ++it;

    for(unsigned int h = 0; h < h_levels.size() - 1; h++)
      level_info.push_back({h_levels[h], dealii_tria_levels[h], *it});

    for(; it != p_levels.end(); ++it)
      level_info.push_back({h_levels.back(), dealii_tria_levels.back(), *it});
  }
  else if(mg_type == MultigridType::chpMG)
  {
    for(unsigned int p = 0; p < p_levels.size() - 2; p++)
      level_info.push_back({h_levels.front(), dealii_tria_levels.front(), p_levels[p]});

    for(unsigned int h = 0; h < h_levels.size(); h++)
      level_info.push_back({h_levels[h], dealii_tria_levels[h], p_levels[p_levels.size() - 2]});

    level_info.push_back({h_levels.back(), dealii_tria_levels.back(), p_levels.back()});
  }
  else
  {
    AssertThrow(false, dealii::ExcMessage("This multigrid type is not implemented!"));
  }

  for(unsigned int l = 1; l < get_number_of_levels(); l++)
  {
    auto fine   = level_info[l];
    auto coarse = level_info[l - 1];

    AssertThrow(
      (fine.h_level() != coarse.h_level()) xor (fine.degree() != coarse.degree()) xor
        (fine.is_dg() != coarse.is_dg()),
      dealii::ExcMessage(
        "Between two consecutive multigrid levels, only one type of transfer is allowed."));
  }

  AssertThrow(h_levels.size() == dealii_tria_levels.size(),
              dealii::ExcMessage("h_levels and dealii_tria_levels have different size."));
}

template<int dim, typename Number, typename MultigridNumber>
void
MultigridPreconditionerBase<dim, Number, MultigridNumber>::initialize_mapping()
{
  multigrid_mappings->initialize_coarse_mappings(*grid, this->get_number_of_h_levels());
}

template<int dim, typename Number, typename MultigridNumber>
dealii::Mapping<dim> const &
MultigridPreconditionerBase<dim, Number, MultigridNumber>::get_mapping(
  unsigned int const h_level) const
{
  return multigrid_mappings->get_mapping(h_level, this->get_number_of_h_levels());
}

template<int dim, typename Number, typename MultigridNumber>
std::shared_ptr<dealii::Mapping<dim> const>
MultigridPreconditionerBase<dim, Number, MultigridNumber>::get_mapping_ptr(
  unsigned int const level) const
{
  auto const         h_level    = level_info[level].h_level();
  unsigned int const n_h_levels = level_info.back().h_level() - level_info.front().h_level() + 1;
  return multigrid_mappings->get_mapping_ptr(h_level, n_h_levels);
}

template<int dim, typename Number, typename MultigridNumber>
unsigned int
MultigridPreconditionerBase<dim, Number, MultigridNumber>::get_number_of_levels() const
{
  AssertThrow(level_info.size() > 0,
              dealii::ExcMessage(
                "MultigridPreconditionerBase: level_info seems to be uninitialized."));

  return level_info.size();
}

template<int dim, typename Number, typename MultigridNumber>
unsigned int
MultigridPreconditionerBase<dim, Number, MultigridNumber>::get_number_of_h_levels() const
{
  AssertThrow(level_info.size() > 0,
              dealii::ExcMessage(
                "MultigridPreconditionerBase: level_info seems to be uninitialized."));

  return (level_info.back().h_level() - level_info.front().h_level() + 1);
}

template<int dim, typename Number, typename MultigridNumber>
void
MultigridPreconditionerBase<dim, Number, MultigridNumber>::initialize_dof_handler_and_constraints(
  bool const                    operator_is_singular,
  unsigned int const            n_components,
  Map_DBC const &               dirichlet_bc,
  Map_DBC_ComponentMask const & dirichlet_bc_component_mask)
{
  this->do_initialize_dof_handler_and_constraints(operator_is_singular,
                                                  n_components,
                                                  dirichlet_bc,
                                                  dirichlet_bc_component_mask,
                                                  this->dof_handlers,
                                                  this->constraints);
}

template<int dim, typename Number, typename MultigridNumber>
void
MultigridPreconditionerBase<dim, Number, MultigridNumber>::
  do_initialize_dof_handler_and_constraints(
    bool                          is_singular,
    unsigned int const            n_components,
    Map_DBC const &               dirichlet_bc,
    Map_DBC_ComponentMask const & dirichlet_bc_component_mask,
    dealii::MGLevelObject<std::shared_ptr<dealii::DoFHandler<dim> const>> & dof_handlers,
    dealii::MGLevelObject<std::shared_ptr<dealii::AffineConstraints<MultigridNumber>>> &
      constraints)
{
  dealii::MGLevelObject<std::shared_ptr<dealii::MGConstrainedDoFs>> constrained_dofs;
  constrained_dofs.resize(0, get_number_of_levels() - 1);
  dof_handlers.resize(0, get_number_of_levels() - 1);
  constraints.resize(0, get_number_of_levels() - 1);

  bool const is_hypercube_mesh_without_hanging_nodes =
    grid->triangulation->all_reference_cells_are_hyper_cube() and
    not(grid->triangulation->has_hanging_nodes());

  AssertThrow(not(is_hdiv) or not(data.involves_h_transfer()) or
                grid->triangulation->n_global_levels() == 1 or
                grid->coarse_triangulations.size() > 0,
              dealii::ExcMessage("Multigrid with h-transfer for H(div) conforming elements "
                                 "requires Grid::coarse_triangulations, see "
                                 "GridData::create_coarse_triangulations."));

  if(not(data.involves_h_transfer()) or (grid->triangulation->n_global_levels() == 1) or
     grid->coarse_triangulations.size() > 0 or not(is_hypercube_mesh_without_hanging_nodes))
  {
    // setup dof-handler and constrained dofs for all multigrid levels
    for_all_levels([&](unsigned int const l) {
      auto const & level = level_info[l];

      std::shared_ptr<dealii::hp::FECollection<dim>> fe =
        is_hdiv ?
          create_finite_element_hdiv<dim>(get_element_type(*grid->triangulation), level.degree()) :
          create_finite_element<dim>(get_element_type(*grid->triangulation),
                                     level.is_dg(),
                                     n_components,
                                     level.degree());

      std::shared_ptr<dealii::Triangulation<dim> const> triangulation;
      if(level.h_level() == level_info.back().h_level()) // fine-level triangulation
      {
        triangulation = grid->triangulation;
      }
      else
      {
        AssertThrow(level.h_level() < grid->coarse_triangulations.size(),
                    dealii::ExcMessage(
                      "The vector coarse_triangulations seems to have incorrect size."));

        triangulation = grid->coarse_triangulations[level.h_level()];
      }

      std::shared_ptr<dealii::DoFHandler<dim>> dof_handler =
        std::make_shared<dealii::DoFHandler<dim>>(*triangulation);

      distribute_dofs(*dof_handler, *fe);

      dof_handlers[l] = dof_handler;

      auto affine_constraints_own = new dealii::AffineConstraints<MultigridNumber>();

      fill_level_constraints(*affine_constraints_own,
                             l,
                             *dof_handler,
                             is_singular,
                             dirichlet_bc,
                             dirichlet_bc_component_mask,
                             get_mapping(level.h_level()));

      constraints[l].reset(affine_constraints_own);
    });
  }
  else
  {
    AssertThrow(is_hypercube_mesh_without_hanging_nodes,
                dealii::ExcMessage(
                  "This implementation only allows globally refined hypercube meshes."));

    // dealii::MGConstrainedDoFs::make_no_normal_flux_constraints() only
    // supports boundaries normal to a coordinate axis.
    AssertThrow(dirichlet_normal_bc.empty(),
                dealii::ExcMessage("Zero normal constraints require the global-coarsening "
                                   "branch, i.e., Grid::coarse_triangulations."));

    // temporal storage for new DoFHandlers and constraints on each p-level
    std::map<MGDoFHandlerIdentifier, std::shared_ptr<dealii::DoFHandler<dim> const>>
      map_dofhandlers;
    std::map<MGDoFHandlerIdentifier, std::shared_ptr<dealii::MGConstrainedDoFs>>
      map_constrained_dofs;

    // setup dof-handler and constrained dofs for each p-level
    for(auto level : p_levels)
    {
      // create finite element
      std::shared_ptr<dealii::hp::FECollection<dim>> fe =
        create_finite_element<dim>(ElementType::Hypercube, level.is_dg, n_components, level.degree);

      // create dof handler
      auto dof_handler = new dealii::DoFHandler<dim>(*grid->triangulation);

      // distribute dofs
      distribute_dofs(*dof_handler, *fe);

      // distribute MG dofs
      dof_handler->distribute_mg_dofs();

      // constrained dofs
      auto constrained_dofs = new dealii::MGConstrainedDoFs();
      constrained_dofs->clear();
      constrained_dofs->initialize(*dof_handler);

      if(not(level.is_dg))
      {
        for(auto it : dirichlet_bc)
        {
          std::set<dealii::types::boundary_id> dirichlet_boundary;
          dirichlet_boundary.insert(it.first);

          dealii::ComponentMask mask    = dealii::ComponentMask();
          auto                  it_mask = dirichlet_bc_component_mask.find(it.first);
          if(it_mask != dirichlet_bc_component_mask.end())
            mask = it_mask->second;

          constrained_dofs->make_zero_boundary_constraints(*dof_handler, dirichlet_boundary, mask);
        }
      }

      // put in temporal storage
      map_dofhandlers[level]      = std::shared_ptr<dealii::DoFHandler<dim> const>(dof_handler);
      map_constrained_dofs[level] = std::shared_ptr<dealii::MGConstrainedDoFs>(constrained_dofs);
    }

    // populate dof-handler and constrained dofs of a certain p-levels to all multigrid levels with
    // the same FE / DoFHandler
    for_all_levels([&](unsigned int const level) {
      auto p_level            = level_info[level].dof_handler_id();
      dof_handlers[level]     = map_dofhandlers[p_level];
      constrained_dofs[level] = map_constrained_dofs[p_level];
    });

    // enable reordering of MG levels to optimize for data locality.
    bool constexpr reorder_data_locality = false;
    if(reorder_data_locality)
    {
      for_all_levels([&](unsigned int const level) {
        dealii::AffineConstraints<MultigridNumber> affine_constraints_own;

        ConstraintUtil::add_constraints<dim>(level_info[level].is_dg(),
                                             is_singular,
                                             *dof_handlers[level],
                                             affine_constraints_own,
                                             *constrained_dofs[level],
                                             grid->periodic_face_pairs,
                                             level_info[level].h_level());

        typename dealii::MatrixFree<dim, MultigridNumber>::AdditionalData additional_data;
        additional_data.tasks_parallel_scheme =
          dealii::MatrixFree<dim, MultigridNumber>::AdditionalData::none;
        additional_data.mg_level = level_info[level].dealii_tria_level();
        dealii::DoFRenumbering::matrix_free_data_locality(const_cast<dealii::DoFHandler<dim> &>(
                                                            *dof_handlers[level]),
                                                          affine_constraints_own,
                                                          additional_data);
      });

      for(auto level : p_levels)
      {
        if(not(level.is_dg))
        {
          map_constrained_dofs[level]->clear();
          map_constrained_dofs[level]->initialize(*map_dofhandlers[level]);
          for(auto it : dirichlet_bc)
          {
            std::set<dealii::types::boundary_id> dirichlet_boundary;
            dirichlet_boundary.insert(it.first);

            dealii::ComponentMask mask    = dealii::ComponentMask();
            auto                  it_mask = dirichlet_bc_component_mask.find(it.first);
            if(it_mask != dirichlet_bc_component_mask.end())
            {
              mask = it_mask->second;
            }

            map_constrained_dofs[level]->make_zero_boundary_constraints(*map_dofhandlers[level],
                                                                        dirichlet_boundary,
                                                                        mask);
          }
        }
      }

      const dealii::DoFHandler<dim> & dof_handler = *dof_handlers.back();
      dof_renumbering.clear();
      dof_renumbering.resize(dof_handler.locally_owned_dofs().n_elements(),
                             dealii::numbers::invalid_unsigned_int);
      std::vector<dealii::types::global_dof_index> dof_indices(dof_handler.get_fe().dofs_per_cell);
      std::vector<dealii::types::global_dof_index> mg_dof_indices(
        dof_handler.get_fe().dofs_per_cell);
      const dealii::IndexSet & active = dof_handler.locally_owned_dofs();
      const dealii::IndexSet & level =
        dof_handler.locally_owned_mg_dofs(level_info.back().h_level());
      for(const auto & cell : dof_handler.active_cell_iterators())
      {
        if(cell->is_locally_owned())
        {
          cell->get_dof_indices(dof_indices);
          cell->get_mg_dof_indices(mg_dof_indices);
          for(unsigned int i = 0; i < dof_indices.size(); ++i)
          {
            if(active.is_element(dof_indices[i]))
            {
              Assert(level.is_element(mg_dof_indices[i]), dealii::ExcInternalError());
              dof_renumbering[level.index_within_set(mg_dof_indices[i])] =
                active.index_within_set(dof_indices[i]);
            }
          }
        }
      }
    }

    for_all_levels([&](unsigned int const level) {
      auto affine_constraints_own = new dealii::AffineConstraints<MultigridNumber>;

      ConstraintUtil::add_constraints<dim>(level_info[level].is_dg(),
                                           is_singular,
                                           *dof_handlers[level],
                                           *affine_constraints_own,
                                           *constrained_dofs[level],
                                           grid->periodic_face_pairs,
                                           level_info[level].h_level());

      constraints[level].reset(affine_constraints_own);
    });
  }
}

template<int dim, typename Number, typename MultigridNumber>
void
MultigridPreconditionerBase<dim, Number, MultigridNumber>::fill_level_constraints(
  dealii::AffineConstraints<MultigridNumber> & affine_constraints,
  unsigned int const                           l,
  dealii::DoFHandler<dim> const &              dof_handler,
  bool const                                   is_singular,
  Map_DBC const &                              dirichlet_bc,
  Map_DBC_ComponentMask const &                dirichlet_bc_component_mask,
  dealii::Mapping<dim> const &                 mapping_normal) const
{
  auto const & level = level_info[l];

  if(level.is_dg() and not(is_hdiv))
  {
    affine_constraints.close();
    return;
  }

  dealii::IndexSet const locally_relevant_dofs =
    dealii::DoFTools::extract_locally_relevant_dofs(dof_handler);
  affine_constraints.reinit(dof_handler.locally_owned_dofs(), locally_relevant_dofs);

  // hanging nodes (needs to be done before imposing periodicity constraints and boundary
  // conditions)
  dealii::DoFTools::make_hanging_node_constraints(dof_handler, affine_constraints);

  // constraints from periodic boundary conditions, processes without cells on this level do not
  // have the DoF indices accessed by deal.II
  if(not(grid->periodic_face_pairs.empty()) and locally_relevant_dofs.n_elements() > 0)
  {
    std::vector<
      dealii::GridTools::PeriodicFacePair<typename dealii::Triangulation<dim>::cell_iterator>>
      periodic_faces;
    if(level.h_level() == level_info.back().h_level()) // fine-level triangulation
    {
      periodic_faces = grid->periodic_face_pairs;
    }
    else
    {
      AssertThrow(grid->coarse_periodic_face_pairs.size() == grid->coarse_triangulations.size(),
                  dealii::ExcMessage("The size of coarse_periodic_face_pairs differs from the "
                                     "size of coarse_triangulations."));

      AssertThrow(level.h_level() < grid->coarse_periodic_face_pairs.size(),
                  dealii::ExcMessage(
                    "The vector coarse_periodic_face_pairs seems to have incorrect size."));

      periodic_faces = grid->coarse_periodic_face_pairs[level.h_level()];
    }

    // change type of dealii cell iterator
    std::vector<
      dealii::GridTools::PeriodicFacePair<typename dealii::DoFHandler<dim>::cell_iterator>>
      periodic_faces_dof =
        GridUtilities::transform_periodic_face_pairs_to_dof_cell_iterator(periodic_faces,
                                                                          dof_handler);

    dealii::DoFTools::make_periodicity_constraints<dim, dim, MultigridNumber>(periodic_faces_dof,
                                                                              affine_constraints);
  }

  // collect all boundary functions and translate to format understood by
  // deal.II to cover all boundaries at once
  dealii::Functions::ZeroFunction<dim, MultigridNumber> zero_function(
    dof_handler.get_fe().n_components());

  auto const & mapping_dummy = get_linear_mapping(*grid->triangulation);

  if(is_hdiv)
  {
    // All DoFs on a boundary face describe the normal component. Ghost cells
    // are included since face integrals read their DoFs.
    std::vector<dealii::types::global_dof_index> face_dof_indices(
      dof_handler.get_fe().n_dofs_per_face());
    for(auto const & cell : dof_handler.active_cell_iterators())
      if(not(cell->is_artificial()) and cell->at_boundary())
        for(unsigned int const face : cell->face_indices())
          if(cell->face(face)->at_boundary() and
             dirichlet_bc.count(cell->face(face)->boundary_id()))
          {
            cell->face(face)->get_dof_indices(face_dof_indices);
            for(auto const dof : face_dof_indices)
              if(not affine_constraints.is_constrained(dof))
                affine_constraints.add_line(dof);
          }
  }
  else
  {
    for(auto & it : dirichlet_bc)
    {
      dealii::ComponentMask mask = dealii::ComponentMask();

      auto it_mask = dirichlet_bc_component_mask.find(it.first);
      if(it_mask != dirichlet_bc_component_mask.end())
        mask = it_mask->second;

      dealii::VectorTools::interpolate_boundary_values(
        mapping_dummy, dof_handler, it.first, zero_function, affine_constraints, mask);
    }
  }

  // Zero normal component after the Dirichlet constraints, which deal.II
  // does not overwrite.
  if(not(dirichlet_normal_bc.empty()))
  {
    AssertThrow(not(level.is_dg()),
                dealii::ExcMessage("Zero normal constraints require continuous elements."));

    dealii::VectorTools::compute_no_normal_flux_constraints(dof_handler,
                                                            0 /* first_vector_component */,
                                                            dirichlet_normal_bc,
                                                            affine_constraints,
                                                            mapping_normal);
  }

  // constrain one dof in the continuous case, see ConstraintUtil::add_constraints()
  if(is_singular and not(level.is_dg()) and affine_constraints.can_store_line(0))
    ConstraintUtil::constrain_dof_of_singular_operator(affine_constraints);

  affine_constraints.close();
}

template<int dim, typename Number, typename MultigridNumber>
void
MultigridPreconditionerBase<dim, Number, MultigridNumber>::initialize_matrix_free_objects()
{
  matrix_free_data_objects.resize(0, get_number_of_levels() - 1);
  matrix_free_objects.resize(0, get_number_of_levels() - 1);

  for_all_levels([&](unsigned int const level) {
    matrix_free_data_objects[level] = std::make_shared<MatrixFreeData<dim, MultigridNumber>>();
    fill_matrix_free_data(*matrix_free_data_objects[level],
                          level,
                          level_info[level].dealii_tria_level());

    matrix_free_objects[level] = std::make_shared<dealii::MatrixFree<dim, MultigridNumber>>();

    matrix_free_objects[level]->reinit(get_mapping(level_info[level].h_level()),
                                       matrix_free_data_objects[level]->get_dof_handler_vector(),
                                       matrix_free_data_objects[level]->get_constraint_vector(),
                                       matrix_free_data_objects[level]->get_quadrature_vector(),
                                       matrix_free_data_objects[level]->data);
  });
}

template<int dim, typename Number, typename MultigridNumber>
void
MultigridPreconditionerBase<dim, Number, MultigridNumber>::update_matrix_free_objects()
{
  for_all_levels([&](unsigned int const level) {
    matrix_free_objects[level]->update_mapping(get_mapping(level_info[level].h_level()));
  });
}

template<int dim, typename Number, typename MultigridNumber>
void
MultigridPreconditionerBase<dim, Number, MultigridNumber>::initialize_operators(
  bool const assemble_matrix)
{
  this->operators.resize(0, this->get_number_of_levels() - 1);

  for_all_levels([&](unsigned int const level) {
    bool const use_matrix_based_operator_level =
      level_info[level].degree() < this->data.min_degree_matrix_free;
    operators[level] =
      this->initialize_operator(level, use_matrix_based_operator_level, assemble_matrix);
  });
}

template<int dim, typename Number, typename MultigridNumber>
std::shared_ptr<MultigridOperatorBase<
  dim,
  typename MultigridPreconditionerBase<dim, Number, MultigridNumber>::MultigridNumber>>
MultigridPreconditionerBase<dim, Number, MultigridNumber>::initialize_operator(
  unsigned int const level,
  bool const         use_matrix_based_operator_level,
  bool const         assemble_matrix)
{
  (void)level;
  (void)use_matrix_based_operator_level;
  (void)assemble_matrix;

  AssertThrow(false,
              dealii::ExcMessage("This function needs to be implemented by derived classes."));

  std::shared_ptr<Operator> op;

  return op;
}

template<int dim, typename Number, typename MultigridNumber>
void
MultigridPreconditionerBase<dim, Number, MultigridNumber>::initialize_smoothers(
  bool const initialize_preconditioner)
{
  // the smoothers of the finer levels run on the device
  if(finest_level_host >= 1)
    this->smoothers.resize(1, finest_level_host);

  for(unsigned int level = 1; level <= finest_level_host; ++level)
    this->initialize_smoother(*this->operators[level], level, initialize_preconditioner);
}

template<int dim, typename Number, typename MultigridNumber>
std::shared_ptr<Portable::OperatorBase<
  typename MultigridPreconditionerBase<dim, Number, MultigridNumber>::MultigridNumber>>
MultigridPreconditionerBase<dim, Number, MultigridNumber>::initialize_operator_device(
  unsigned int const level)
{
  (void)level;

  AssertThrow(false,
              dealii::ExcMessage("Multigrid on the GPU is not implemented for this operator."));

  return nullptr;
}

template<int dim, typename Number, typename MultigridNumber>
std::shared_ptr<MultigridTransferBase<
  typename MultigridPreconditionerBase<dim, Number, MultigridNumber>::VectorTypeDevice>>
MultigridPreconditionerBase<dim, Number, MultigridNumber>::create_corrected_transfer_device(
  std::shared_ptr<MultigridTransferBase<VectorTypeDevice>> const &,
  dealii::MGLevelObject<std::shared_ptr<Portable::OperatorBase<MultigridNumber>>> const &,
  dealii::MGLevelObject<std::shared_ptr<SmootherBase<VectorTypeDevice>>> const &) const
{
  return nullptr;
}

template<int dim, typename Number, typename MultigridNumber>
void
MultigridPreconditionerBase<dim, Number, MultigridNumber>::initialize_multigrid_device(
  bool const initialize_preconditioners)
{
  AssertThrow(dof_renumbering.empty(),
              dealii::ExcMessage("Renumbered degrees of freedom are not implemented on the GPU."));

  unsigned int const finest_level = get_number_of_levels() - 1;
  dealii::MGLevelObject<std::shared_ptr<Portable::OperatorBase<MultigridNumber>>> operators_device(
    finest_level_host, finest_level);
  for(unsigned int level = finest_level_host; level <= finest_level; ++level)
  {
    AssertThrow(level_info[level].dealii_tria_level() == dealii::numbers::invalid_unsigned_int,
                dealii::ExcMessage("Multigrid on the GPU needs global coarsening, i.e. "
                                   "TriangulationType::Distributed or FullyDistributed with coarse "
                                   "triangulations (GridData::create_coarse_triangulations)."));

    operators_device[level] = this->initialize_operator_device(level);
  }

  VectorTypeMG vector_coarse_grid;
  operators[finest_level_host]->initialize_dof_vector(vector_coarse_grid);

  Portable::CoarseGridSolverInterface<MultigridNumber> const * coarse_grid_solver_device =
    coarse_grid_solver.get();
  if(finest_level_host > 0)
  {
    typedef MultigridAlgorithm<VectorTypeMG, Operator, Smoother> Algorithm;
    v_cycle_host =
      std::make_shared<CoarseGridVCycle<MultigridNumber, Algorithm>>(*multigrid_algorithm);
    coarse_grid_solver_device = v_cycle_host.get();
  }

  multigrid_device = std::make_shared<Portable::Multigrid<dim, MultigridNumber>>(
    operators_device,
    dof_handlers,
    constraints,
    matrix_free_objects,
    operators[finest_level]->get_dof_index(),
    *coarse_grid_solver_device,
    vector_coarse_grid,
    data.smoother_data,
    [&](auto const & transfer, auto const & operators_level, auto const & smoothers_level) {
      return create_corrected_transfer_device(transfer, operators_level, smoothers_level);
    },
    mpi_comm);

  if(initialize_preconditioners)
    multigrid_device->update();
}

template<int dim, typename Number, typename MultigridNumber>
void
MultigridPreconditionerBase<dim, Number, MultigridNumber>::reinit_constraints_device()
{
  if(device == Device::GPU)
  {
    multigrid_device->reinit_constraints(dof_handlers, constraints);

    this->update_needed = true;
  }
}

template<int dim, typename Number, typename MultigridNumber>
void
MultigridPreconditionerBase<dim, Number, MultigridNumber>::update()
{
  ProfilerScope const scope("Update multigrid");

  // do nothing in base class (has to be implemented by derived classes if necessary)
}

template<int dim, typename Number, typename MultigridNumber>
std::shared_ptr<TimerTree>
MultigridPreconditionerBase<dim, Number, MultigridNumber>::get_timings() const
{
  if(multigrid_algorithm == nullptr)
    return std::make_shared<TimerTree>();

  return multigrid_algorithm->get_timings();
}

template<int dim, typename Number, typename MultigridNumber>
void
MultigridPreconditionerBase<dim, Number, MultigridNumber>::print_level_timings(
  dealii::ConditionalOStream const & pcout) const
{
  if(multigrid_algorithm)
    multigrid_algorithm->print_level_timings(pcout);
}

template<int dim, typename Number, typename MultigridNumber>
void
MultigridPreconditionerBase<dim, Number, MultigridNumber>::vmult(VectorType &       dst,
                                                                 VectorType const & src) const
{
  ProfilerScope const scope("Multigrid");

  AssertThrow(not this->update_needed,
              dealii::ExcMessage(
                "Multigrid preconditioner can not be applied because it needs to be updated."));

  if(device == Device::CPU)
    multigrid_algorithm->vmult(dof_renumbering, dst, src);
  else
    multigrid_device->vmult(dst, src);
}

template<int dim, typename Number, typename MultigridNumber>
void
MultigridPreconditionerBase<dim, Number, MultigridNumber>::vmult_device(
  Portable::VectorDevice<Number> &       dst,
  Portable::VectorDevice<Number> const & src) const
{
  AssertThrow(device == Device::GPU, dealii::ExcMessage("Multigrid is set up for the CPU."));

  AssertThrow(not this->update_needed,
              dealii::ExcMessage(
                "Multigrid preconditioner can not be applied because it needs to be updated."));

  multigrid_device->vmult(dst, src);
}

template<int dim, typename Number, typename MultigridNumber>
unsigned int
MultigridPreconditionerBase<dim, Number, MultigridNumber>::solve(VectorType &       dst,
                                                                 VectorType const & src) const
{
  AssertThrow(not this->update_needed,
              dealii::ExcMessage(
                "Multigrid preconditioner can not be applied because it needs to be updated."));

  AssertThrow(device == Device::CPU, dealii::ExcMessage("Not implemented on the GPU."));

  return multigrid_algorithm->solve(dst, src);
}

template<int dim, typename Number, typename MultigridNumber>
void
MultigridPreconditionerBase<dim, Number, MultigridNumber>::apply_smoother_on_fine_level(
  VectorTypeMG &       dst,
  VectorTypeMG const & src) const
{
  AssertThrow(device == Device::CPU, dealii::ExcMessage("Not implemented on the GPU."));

  this->smoothers[this->smoothers.max_level()]->vmult(dst, src);
}

template<int dim, typename Number, typename MultigridNumber>
void
MultigridPreconditionerBase<dim, Number, MultigridNumber>::initialize_smoother(
  Operator &   mg_operator,
  unsigned int level,
  bool const   initialize_preconditioner)
{
  AssertThrow(level > 0 and level < this->get_number_of_levels(),
              dealii::ExcMessage(
                "Multigrid level is invalid when initializing multigrid smoother!"));

  AssertThrow(level_info[level].is_dg() or
                data.smoother_data.preconditioner != PreconditionerSmoother::BlockJacobi,
              dealii::ExcMessage("PreconditionerSmoother::BlockJacobi is only implemented for DG, "
                                 "but multigrid level " +
                                 std::to_string(level) +
                                 " uses continuous elements, e.g., due to a multigrid type with "
                                 "c-transfer (MultigridType::cphMG). Use "
                                 "PreconditionerSmoother::PointJacobi instead."));

  switch(data.smoother_data.smoother)
  {
    case MultigridSmoother::Chebyshev:
    {
      typedef ChebyshevSmoother<Operator, VectorTypeMG> Chebyshev;
      smoothers[level] = std::make_shared<Chebyshev>();

      typename Chebyshev::AdditionalData smoother_data;
      smoother_data.preconditioner  = data.smoother_data.preconditioner;
      smoother_data.smoothing_range = data.smoother_data.smoothing_range;
      smoother_data.degree          = data.smoother_data.iterations;
      smoother_data.iterations_eigenvalue_estimation =
        data.smoother_data.iterations_eigenvalue_estimation;
      // only for DG, see ChebyshevSmoother
      smoother_data.use_fused_eigenvalue_estimation = level_info[level].is_dg();
      smoother_data.vertex_patch                    = data.smoother_data.vertex_patch;

      std::shared_ptr<Chebyshev> smoother = std::dynamic_pointer_cast<Chebyshev>(smoothers[level]);
      smoother->setup(mg_operator, initialize_preconditioner, smoother_data);
      break;
    }
    case MultigridSmoother::GMRES:
    {
      typedef GMRESSmoother<Operator, VectorTypeMG> GMRES;
      smoothers[level] = std::make_shared<GMRES>();

      typename GMRES::AdditionalData smoother_data;
      smoother_data.preconditioner       = data.smoother_data.preconditioner;
      smoother_data.number_of_iterations = data.smoother_data.iterations;
      smoother_data.vertex_patch         = data.smoother_data.vertex_patch;

      std::shared_ptr<GMRES> smoother = std::dynamic_pointer_cast<GMRES>(smoothers[level]);
      smoother->setup(mg_operator, initialize_preconditioner, smoother_data);
      break;
    }
    case MultigridSmoother::CG:
    {
      typedef CGSmoother<Operator, VectorTypeMG> CG;
      smoothers[level] = std::make_shared<CG>();

      typename CG::AdditionalData smoother_data;
      smoother_data.preconditioner       = data.smoother_data.preconditioner;
      smoother_data.number_of_iterations = data.smoother_data.iterations;
      smoother_data.vertex_patch         = data.smoother_data.vertex_patch;

      std::shared_ptr<CG> smoother = std::dynamic_pointer_cast<CG>(smoothers[level]);
      smoother->setup(mg_operator, initialize_preconditioner, smoother_data);
      break;
    }
    case MultigridSmoother::Jacobi:
    {
      typedef JacobiSmoother<Operator, VectorTypeMG> Jacobi;
      smoothers[level] = std::make_shared<Jacobi>();

      typename Jacobi::AdditionalData smoother_data;
      smoother_data.preconditioner            = data.smoother_data.preconditioner;
      smoother_data.number_of_smoothing_steps = data.smoother_data.iterations;
      smoother_data.damping_factor            = data.smoother_data.relaxation_factor;
      smoother_data.vertex_patch              = data.smoother_data.vertex_patch;

      std::shared_ptr<Jacobi> smoother = std::dynamic_pointer_cast<Jacobi>(smoothers[level]);
      smoother->setup(mg_operator, initialize_preconditioner, smoother_data);
      break;
    }
    default:
    {
      AssertThrow(false, dealii::ExcMessage("Specified MultigridSmoother not implemented!"));
    }
  }
}

template<int dim, typename Number, typename MultigridNumber>
void
MultigridPreconditionerBase<dim, Number, MultigridNumber>::update_smoothers(
  bool const geometry_has_changed)
{
  for(unsigned int level = 1; level <= finest_level_host; ++level)
    smoothers[level]->update();

  if(device == Device::GPU)
    multigrid_device->update(geometry_has_changed);
}

template<int dim, typename Number, typename MultigridNumber>
void
MultigridPreconditionerBase<dim, Number, MultigridNumber>::update_coarse_solver()
{
  coarse_grid_solver->update();
}

template<int dim, typename Number, typename MultigridNumber>
void
MultigridPreconditionerBase<dim, Number, MultigridNumber>::initialize_coarse_solver(
  bool const operator_is_singular,
  bool const initialize_preconditioners)
{
  Operator & coarse_operator = *operators[0];

  // small problems are faster on the CPU
  AMGData const & amg_data = data.coarse_problem.amg_data;
  Device const    device_amg =
    (device == Device::GPU and finest_level_host == 0 and amg_data.amg_type == AMGType::ML and
     dof_handlers[0]->n_dofs() > amg_data.min_unknowns_device) ?
         Device::GPU :
         Device::CPU;

  switch(data.coarse_problem.solver)
  {
    case MultigridCoarseGridSolver::Chebyshev:
    {
      coarse_grid_solver =
        std::make_shared<MGCoarseChebyshev<Operator>>(coarse_operator,
                                                      initialize_preconditioners,
                                                      data.coarse_problem.solver_data.rel_tol,
                                                      data.coarse_problem.preconditioner,
                                                      operator_is_singular);
      break;
    }
    case MultigridCoarseGridSolver::CG:
    case MultigridCoarseGridSolver::GMRES:
    {
      typename MGCoarseKrylov<dim, Operator>::AdditionalData additional_data;

      additional_data.solver_type = data.coarse_problem.solver;

      additional_data.solver_data          = data.coarse_problem.solver_data;
      additional_data.operator_is_singular = operator_is_singular;
      additional_data.preconditioner       = data.coarse_problem.preconditioner;
      additional_data.amg_data             = data.coarse_problem.amg_data;
      additional_data.device_amg           = device_amg;
      additional_data.vertex_patch         = data.smoother_data.vertex_patch;

      coarse_grid_solver = std::make_shared<MGCoarseKrylov<dim, Operator>>(
        coarse_operator, initialize_preconditioners, additional_data, mpi_comm);

      break;
    }
    case MultigridCoarseGridSolver::AMG:
    {
      if(data.coarse_problem.amg_data.amg_type == AMGType::ML or
         data.coarse_problem.amg_data.amg_type == AMGType::BoomerAMG)
      {
        coarse_grid_solver = std::make_shared<MGCoarseAMG<dim, Operator>>(
          coarse_operator, initialize_preconditioners, data.coarse_problem.amg_data, device_amg);
      }
      else
      {
        AssertThrow(false, dealii::ExcNotImplemented());
      }

      break;
    }
    case MultigridCoarseGridSolver::Direct:
    {
      AssertThrow(not operator_is_singular,
                  dealii::ExcMessage(
                    "MultigridCoarseGridSolver::Direct does not support singular operators."));
      coarse_grid_solver =
        std::make_shared<MGCoarseDirect<Operator>>(coarse_operator,
                                                   initialize_preconditioners,
                                                   data.coarse_problem.direct_solver);
      break;
    }
    default:
    {
      AssertThrow(false, dealii::ExcMessage("Unknown coarse-grid solver specified."));
    }
  }
}

template<int dim, typename Number, typename MultigridNumber>
void
MultigridPreconditionerBase<dim, Number, MultigridNumber>::initialize_transfer_operators()
{
  unsigned int const dof_index = 0;
  this->do_initialize_transfer_operators(transfers, dof_index);
}

template<int dim, typename Number, typename MultigridNumber>
void
MultigridPreconditionerBase<dim, Number, MultigridNumber>::do_initialize_transfer_operators(
  std::shared_ptr<MultigridTransfer<dim, MultigridNumber, VectorTypeMG>> & transfers,
  unsigned int const                                                       dof_index)
{
  transfers = std::make_shared<MultigridTransfer<dim, MultigridNumber, VectorTypeMG>>();

  transfers->reinit(matrix_free_objects, dof_index, level_info);
}

template<int dim, typename Number, typename MultigridNumber>
MultigridTransferBase<
  typename MultigridPreconditionerBase<dim, Number, MultigridNumber>::VectorTypeMG> const &
MultigridPreconditionerBase<dim, Number, MultigridNumber>::get_multigrid_transfer() const
{
  return *transfers;
}

template<int dim, typename Number, typename MultigridNumber>
MultigridDiagnosticInfo
MultigridPreconditionerBase<dim, Number, MultigridNumber>::get_multigrid_diagnostic_info() const
{
  MultigridDiagnosticInfo info;
  info.is_multigrid = true;
  info.n_levels     = this->get_number_of_levels();

  switch(data.type)
  {
    case MultigridType::hMG:
      info.mg_type = "hMG";
      break;
    case MultigridType::chMG:
      info.mg_type = "chMG";
      break;
    case MultigridType::hcMG:
      info.mg_type = "hcMG";
      break;
    case MultigridType::cMG:
      info.mg_type = "cMG";
      break;
    case MultigridType::pMG:
      info.mg_type = "pMG";
      break;
    case MultigridType::cpMG:
      info.mg_type = "cpMG";
      break;
    case MultigridType::pcMG:
      info.mg_type = "pcMG";
      break;
    case MultigridType::hpMG:
      info.mg_type = "hpMG";
      break;
    case MultigridType::chpMG:
      info.mg_type = "chpMG";
      break;
    case MultigridType::hcpMG:
      info.mg_type = "hcpMG";
      break;
    case MultigridType::hpcMG:
      info.mg_type = "hpcMG";
      break;
    case MultigridType::phMG:
      info.mg_type = "phMG";
      break;
    case MultigridType::cphMG:
      info.mg_type = "cphMG";
      break;
    case MultigridType::pchMG:
      info.mg_type = "pchMG";
      break;
    case MultigridType::phcMG:
      info.mg_type = "phcMG";
      break;
    default:
      info.mg_type = "Undefined";
      break;
  }

  auto const precond_str = [&]() -> std::string {
    switch(data.coarse_problem.preconditioner)
    {
      case MultigridCoarseGridPreconditioner::None:
        return "None";
      case MultigridCoarseGridPreconditioner::PointJacobi:
        return "PointJacobi";
      case MultigridCoarseGridPreconditioner::BlockJacobi:
        return "BlockJacobi";
      case MultigridCoarseGridPreconditioner::AMG:
        return "AMG";
      case MultigridCoarseGridPreconditioner::VertexPatch:
        return "VertexPatch";
      default:
        return "Unknown";
    }
  }();

  switch(data.coarse_problem.solver)
  {
    case MultigridCoarseGridSolver::Chebyshev:
      info.coarse_solver = "Chebyshev+" + precond_str;
      break;
    case MultigridCoarseGridSolver::CG:
      info.coarse_solver = "CG+" + precond_str;
      break;
    case MultigridCoarseGridSolver::GMRES:
      info.coarse_solver = "GMRES+" + precond_str;
      break;
    case MultigridCoarseGridSolver::AMG:
      info.coarse_solver = "AMG";
      break;
    case MultigridCoarseGridSolver::Direct:
      if(data.coarse_problem.direct_solver == MultigridCoarseGridDirectSolver::AmesosKLU)
        info.coarse_solver = "Direct(AmesosKLU)";
      else if(data.coarse_problem.direct_solver == MultigridCoarseGridDirectSolver::PETScMUMPS)
        info.coarse_solver = "Direct(PETScMUMPS)";
      else if(data.coarse_problem.direct_solver == MultigridCoarseGridDirectSolver::MUMPSFloat)
        info.coarse_solver = "Direct(MUMPSFloat)";
      else
        info.coarse_solver = "Direct(PETScMUMPSBLR)";
      break;
    default:
      info.coarse_solver = "Unknown";
      break;
  }

  info.level_h.reserve(info.n_levels);
  info.level_degree.reserve(info.n_levels);
  info.level_global_cells.reserve(info.n_levels);
  info.level_global_dofs.reserve(info.n_levels);
  for(unsigned int l = 0; l < info.n_levels; ++l)
  {
    info.level_h.push_back(level_info[l].h_level());
    info.level_degree.push_back(level_info[l].degree());
    dealii::types::global_cell_index const local_cells =
      (matrix_free_objects[l].get() != nullptr) ?
        static_cast<dealii::types::global_cell_index>(matrix_free_objects[l]->n_physical_cells()) :
        0;
    info.level_global_cells.push_back(dealii::Utilities::MPI::sum(local_cells, mpi_comm));
    info.level_global_dofs.push_back(
      (dof_handlers[l].get() != nullptr) ? dof_handlers[l]->n_dofs() : 0);
  }

  if(coarse_grid_solver.get() != nullptr)
  {
    auto const [calls, iters]     = coarse_grid_solver->get_coarse_solver_work_stats();
    info.coarse_solve_calls       = calls;
    info.coarse_solver_iterations = iters;
  }

  return info;
}

template<int dim, typename Number, typename MultigridNumber>
void
MultigridPreconditionerBase<dim, Number, MultigridNumber>::initialize_multigrid_algorithm()
{
  operators_host.resize(0, finest_level_host);
  for(unsigned int level = 0; level <= finest_level_host; ++level)
    operators_host[level] = operators[level];

  multigrid_algorithm = std::make_shared<MultigridAlgorithm<VectorTypeMG, Operator, Smoother>>(
    operators_host, *coarse_grid_solver, this->get_multigrid_transfer(), smoothers, mpi_comm);
  multigrid_algorithm->set_record_level_timings(data.smoother_data.vertex_patch.print_timings);
}

template class MultigridPreconditionerBase<2, float, float>;
template class MultigridPreconditionerBase<2, double, float>;
template class MultigridPreconditionerBase<2, double, double>;

template class MultigridPreconditionerBase<3, float, float>;
template class MultigridPreconditionerBase<3, double, float>;
template class MultigridPreconditionerBase<3, double, double>;

} // namespace ExaDG
