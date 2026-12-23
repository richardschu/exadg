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

// deal.II
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/fe/fe_dgq.h>
#include <deal.II/fe/fe_pyramid_p.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_raviart_thomas.h>
#include <deal.II/fe/fe_simplex_bdm.h>
#include <deal.II/fe/fe_simplex_p.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/fe/fe_wedge_p.h>

// ExaDG
#include <exadg/operators/finite_element.h>
#include <exadg/utilities/exceptions.h>

namespace ExaDG
{
namespace
{
/**
 * Scalar finite element for one type of cell. If `is_mixed` is true, all types
 * of cells use the same support points on shared faces.
 */
template<int dim>
std::unique_ptr<dealii::FiniteElement<dim>>
create_scalar_finite_element(dealii::ReferenceCell<dim> const & reference_cell,
                             bool const                         is_dg,
                             unsigned int const                 degree,
                             bool const                         is_mixed)
{
  if(reference_cell.is_hyper_cube())
  {
    if(is_dg)
      return std::make_unique<dealii::FE_DGQ<dim>>(degree);
    // The support points of the other types of cells are equidistant, which
    // makes a difference to the Gauss-Lobatto points for degree >= 3.
    else if(is_mixed and degree >= 3)
      return std::make_unique<dealii::FE_Q<dim>>(
        dealii::QIterated<1>(dealii::QTrapezoid<1>(), degree));
    else
      return std::make_unique<dealii::FE_Q<dim>>(degree);
  }
  else if(reference_cell.is_simplex())
  {
    if(is_dg)
      return std::make_unique<dealii::FE_SimplexDGP<dim>>(degree);
    else
      return std::make_unique<dealii::FE_SimplexP<dim>>(degree);
  }
  else if constexpr(dim == 3)
  {
    if(reference_cell == dealii::ReferenceCells::Wedge)
    {
      if(is_dg)
        return std::make_unique<dealii::FE_WedgeDGP<dim>>(degree);
      else
        return std::make_unique<dealii::FE_WedgeP<dim>>(degree);
    }
    else if(reference_cell == dealii::ReferenceCells::Pyramid)
    {
      if(is_dg)
        return std::make_unique<dealii::FE_PyramidDGP<dim>>(degree);
      else
        return std::make_unique<dealii::FE_PyramidP<dim>>(degree);
    }
  }

  AssertThrow(false, ExcNotImplemented());
  return nullptr;
}
} // namespace

template<int dim>
std::vector<dealii::ReferenceCell<dim>>
get_reference_cells(ElementType const & element_type)
{
  if(element_type == ElementType::Hypercube)
    return {dealii::ReferenceCells::get_hypercube<dim>()};
  else if(element_type == ElementType::Simplex)
    return {dealii::ReferenceCells::get_simplex<dim>()};

  AssertThrow(element_type == ElementType::Mixed, ExcNotImplemented());

  std::vector<dealii::ReferenceCell<dim>> reference_cells = {
    dealii::ReferenceCells::get_hypercube<dim>(), dealii::ReferenceCells::get_simplex<dim>()};
  if constexpr(dim == 3)
  {
    reference_cells.push_back(dealii::ReferenceCells::Wedge);
    reference_cells.push_back(dealii::ReferenceCells::Pyramid);
  }
  return reference_cells;
}

template<int dim>
std::shared_ptr<dealii::hp::FECollection<dim>>
create_finite_element(ElementType const & element_type,
                      bool const          is_dg,
                      unsigned int const  n_components,
                      unsigned int const  degree)
{
  bool const is_mixed = element_type == ElementType::Mixed;

  AssertThrow(not(is_mixed) or degree <= 3,
              dealii::ExcMessage("Mixed meshes are only supported up to degree 3."));

  auto fe = std::make_shared<dealii::hp::FECollection<dim>>();

  // For n_components = 1, we would not need FESystem around the finite element.
  // We do this nevertheless in order to use the same code path for all cases,
  // since this is not a performance-critical part of the code.
  for(auto const & reference_cell : get_reference_cells<dim>(element_type))
    fe->push_back(dealii::FESystem<dim>(
      *create_scalar_finite_element<dim>(reference_cell, is_dg, degree, is_mixed), n_components));

  return fe;
}

template<int dim>
std::shared_ptr<dealii::hp::FECollection<dim>>
create_finite_element_hdiv(ElementType const & element_type, unsigned int const degree)
{
  AssertThrow(element_type != ElementType::Mixed,
              dealii::ExcMessage("H(div) conforming elements are not available for mixed meshes."));

  auto fe = std::make_shared<dealii::hp::FECollection<dim>>();

  if(element_type == ElementType::Hypercube)
  {
    // The constructor of FE_RaviartThomasNodal takes the degree in tangential
    // direction as an argument.
    fe->push_back(dealii::FE_RaviartThomasNodal<dim>(degree - 1));
  }
  else if(element_type == ElementType::Simplex)
  {
    fe->push_back(dealii::FE_SimplexBDM<dim>(degree));
  }
  else
  {
    AssertThrow(false, ExcNotImplemented());
  }

  return fe;
}

template<int dim>
void
distribute_dofs(dealii::DoFHandler<dim> & dof_handler, dealii::hp::FECollection<dim> const & fe)
{
  if(fe.size() > 1)
  {
    for(auto const & cell : dof_handler.active_cell_iterators())
    {
      if(cell->is_locally_owned())
      {
        unsigned int index = 0;
        while(index < fe.size() and fe[index].reference_cell() != cell->reference_cell())
          ++index;
        AssertThrow(index < fe.size(),
                    dealii::ExcMessage("There is no finite element for this type of cell."));
        cell->set_active_fe_index(index);
      }
    }
  }

  dof_handler.distribute_dofs(fe);
}

unsigned int
get_dofs_per_element_simplex_scalar(unsigned int const n_points_1d, unsigned int const dim)
{
  if(n_points_1d == 0)
    return 0;
  else if(n_points_1d == 1)
    return 1;
  else
  {
    unsigned int scalar_inner_dofs = 1;
    for(unsigned int d = 0; d < dim; ++d)
      scalar_inner_dofs = (scalar_inner_dofs * (n_points_1d + d)) / (d + 1);

    return scalar_inner_dofs;
  }
}

double
get_dofs_per_element(ExaDG::ElementType const element_type,
                     bool const               is_dg,
                     unsigned int const       n_components,
                     unsigned int const       degree,
                     unsigned int const       dim)
{
  double scalar_dofs_per_element = 0.;

  if(element_type == ElementType::Hypercube)
  {
    unsigned int n_points_1d = degree;
    if(is_dg)
      n_points_1d += 1;

    scalar_dofs_per_element = dealii::Utilities::pow(n_points_1d, dim);
  }
  else if(element_type == ElementType::Simplex)
  {
    unsigned int n_points_1d = degree + 1;

    if(is_dg)
    {
      scalar_dofs_per_element = get_dofs_per_element_simplex_scalar(n_points_1d, dim);
    }
    else // continuous Galerkin
    {
      if(dim == 2)
      {
        // consider a quadrilateral element that is subdivided into 2 triangular
        // elements; the quadrilateral element has one unique corner shared by 2
        // triangular elements; each face/edge is shared by 2 triangular
        // elements; inner dofs are unique per triangular element

        scalar_dofs_per_element = 1. / 2.;                      // corners
        scalar_dofs_per_element += 3. * (n_points_1d - 2) / 2.; // faces/edges
        if(n_points_1d >= 3)
        {
          scalar_dofs_per_element +=
            get_dofs_per_element_simplex_scalar(n_points_1d - 3, dim); // inner
        }
      }
      else if(dim == 3)
      {
        // consider a hexahedral element that is subdivided into 5 tetrahedral
        // elements; the "hexahedral element" has one unique corner shared by 5
        // tetrahedral elements; assume that each of the 6 unique edges of the
        // "hexahedral element" (with 5 tets inside) is shared by 5 tetrahedra;
        // and each of the 4 unique faces per tetrahedral element is shared by 2
        // tetrahedra; inner dofs are unique per tetrahedral element

        scalar_dofs_per_element = 1. / 5.;                      // corners
        scalar_dofs_per_element += 6. * (n_points_1d - 2) / 5.; // edges
        if(n_points_1d >= 3)
        {
          scalar_dofs_per_element +=
            4. * get_dofs_per_element_simplex_scalar(n_points_1d - 3, dim - 1) / 2.; // faces
        }
        if(n_points_1d >= 4)
        {
          scalar_dofs_per_element +=
            get_dofs_per_element_simplex_scalar(n_points_1d - 4, dim); // inner
        }
      }
      else
      {
        AssertThrow(false, dealii::ExcMessage("Not implemented."));
      }
    }
  }
  else
  {
    AssertThrow(false, ExcNotImplemented());
  }

  return scalar_dofs_per_element * n_components;
}

// quadrature rules for faces of 2d cells
template std::vector<dealii::ReferenceCell<1>>
get_reference_cells<1>(ElementType const & element_type);

template std::vector<dealii::ReferenceCell<2>>
get_reference_cells<2>(ElementType const & element_type);

template std::shared_ptr<dealii::hp::FECollection<2>>
create_finite_element<2>(ElementType const & element_type,
                         bool const          is_dg,
                         unsigned int const  n_components,
                         unsigned int const  degree);

template std::shared_ptr<dealii::hp::FECollection<2>>
create_finite_element_hdiv<2>(ElementType const & element_type, unsigned int const degree);

template void
distribute_dofs<2>(dealii::DoFHandler<2> & dof_handler, dealii::hp::FECollection<2> const & fe);

template std::vector<dealii::ReferenceCell<3>>
get_reference_cells<3>(ElementType const & element_type);

template std::shared_ptr<dealii::hp::FECollection<3>>
create_finite_element<3>(ElementType const & element_type,
                         bool const          is_dg,
                         unsigned int const  n_components,
                         unsigned int const  degree);

template std::shared_ptr<dealii::hp::FECollection<3>>
create_finite_element_hdiv<3>(ElementType const & element_type, unsigned int const degree);

template void
distribute_dofs<3>(dealii::DoFHandler<3> & dof_handler, dealii::hp::FECollection<3> const & fe);

} // namespace ExaDG
