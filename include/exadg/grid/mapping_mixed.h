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

#ifndef EXADG_GRID_MAPPING_MIXED_H_
#define EXADG_GRID_MAPPING_MIXED_H_

// C/C++
#include <functional>
#include <memory>
#include <vector>

// deal.II
#include <deal.II/base/bounding_box.h>
#include <deal.II/fe/mapping.h>
#include <deal.II/grid/reference_cell.h>
#include <deal.II/hp/q_collection.h>

namespace ExaDG
{
/**
 * Mapping for meshes with several types of cells. It holds one mapping per
 * type of cell and selects the one that is compatible with the given cell.
 *
 * The internal data of dealii::FEValues objects is created for a type of cell
 * once the first cell of this type is visited. Hence, this class can be used
 * like any other dealii::Mapping, e.g., with dealii::FEValues,
 * dealii::MatrixFree, dealii::DataOut, and
 * dealii::Utilities::MPI::RemotePointEvaluation.
 */
template<int dim>
class MixedMapping : public dealii::Mapping<dim>
{
public:
  typedef dealii::Mapping<dim>                                                   Base;
  typedef typename dealii::Triangulation<dim>::cell_iterator                     CellIterator;
  typedef typename Base::InternalDataBase                                        InternalDataBase;
  typedef dealii::internal::FEValuesImplementation::MappingRelatedData<dim, dim> MappingRelatedData;

  /**
   * Constructor. Each type of cell needs exactly one compatible mapping.
   */
  explicit MixedMapping(std::vector<std::shared_ptr<Base const>> const & mappings)
    : mappings(mappings)
  {
  }

  std::unique_ptr<Base>
  clone() const override
  {
    std::vector<std::shared_ptr<Base const>> clones;
    for(auto const & mapping : mappings)
      clones.push_back(mapping->clone());
    return std::make_unique<MixedMapping<dim>>(clones);
  }

  boost::container::small_vector<dealii::Point<dim>, dealii::ReferenceCells::max_n_vertices<dim>()>
  get_vertices(CellIterator const & cell) const override
  {
    return get_mapping(cell).get_vertices(cell);
  }

  dealii::Point<dim>
  get_center(CellIterator const & cell, bool const map_barycenter_of_reference_cell) const override
  {
    return get_mapping(cell).get_center(cell, map_barycenter_of_reference_cell);
  }

  dealii::BoundingBox<dim>
  get_bounding_box(CellIterator const & cell) const override
  {
    return get_mapping(cell).get_bounding_box(cell);
  }

  bool
  preserves_vertex_locations() const override
  {
    for(auto const & mapping : mappings)
      if(not mapping->preserves_vertex_locations())
        return false;
    return true;
  }

  bool
  is_compatible_with(dealii::ReferenceCell<dim> const & reference_cell) const override
  {
    for(auto const & mapping : mappings)
      if(mapping->is_compatible_with(reference_cell))
        return true;
    return false;
  }

  dealii::Point<dim>
  transform_unit_to_real_cell(CellIterator const &       cell,
                              dealii::Point<dim> const & p) const override
  {
    return get_mapping(cell).transform_unit_to_real_cell(cell, p);
  }

  dealii::Point<dim>
  transform_real_to_unit_cell(CellIterator const &       cell,
                              dealii::Point<dim> const & p) const override
  {
    return get_mapping(cell).transform_real_to_unit_cell(cell, p);
  }

  void
  transform_points_real_to_unit_cell(
    CellIterator const &                                cell,
    dealii::ArrayView<dealii::Point<dim> const> const & real_points,
    dealii::ArrayView<dealii::Point<dim>> const &       unit_points) const override
  {
    get_mapping(cell).transform_points_real_to_unit_cell(cell, real_points, unit_points);
  }

  void
  transform(dealii::ArrayView<dealii::Tensor<1, dim> const> const & input,
            dealii::MappingKind const                               kind,
            InternalDataBase const &                                internal,
            dealii::ArrayView<dealii::Tensor<1, dim>> const &       output) const override
  {
    do_transform(input, kind, internal, output);
  }

  void
  transform(dealii::ArrayView<dealii::DerivativeForm<1, dim, dim> const> const & input,
            dealii::MappingKind const                                            kind,
            InternalDataBase const &                                             internal,
            dealii::ArrayView<dealii::Tensor<2, dim>> const & output) const override
  {
    do_transform(input, kind, internal, output);
  }

  void
  transform(dealii::ArrayView<dealii::Tensor<2, dim> const> const & input,
            dealii::MappingKind const                               kind,
            InternalDataBase const &                                internal,
            dealii::ArrayView<dealii::Tensor<2, dim>> const &       output) const override
  {
    do_transform(input, kind, internal, output);
  }

  void
  transform(dealii::ArrayView<dealii::DerivativeForm<2, dim, dim> const> const & input,
            dealii::MappingKind const                                            kind,
            InternalDataBase const &                                             internal,
            dealii::ArrayView<dealii::Tensor<3, dim>> const & output) const override
  {
    do_transform(input, kind, internal, output);
  }

  void
  transform(dealii::ArrayView<dealii::Tensor<3, dim> const> const & input,
            dealii::MappingKind const                               kind,
            InternalDataBase const &                                internal,
            dealii::ArrayView<dealii::Tensor<3, dim>> const &       output) const override
  {
    do_transform(input, kind, internal, output);
  }

protected:
  /**
   * Gives access to the protected functions of other mappings.
   */
  struct Access : public Base
  {
    using Base::fill_fe_face_values;
    using Base::fill_fe_subface_values;
    using Base::fill_fe_values;
    using Base::get_data;
    using Base::get_face_data;
    using Base::get_subface_data;
    using Base::requires_update_flags;
  };

  /**
   * Internal data of the mappings of all types of cells.
   */
  class InternalData : public InternalDataBase
  {
  public:
    void
    reinit(dealii::UpdateFlags const       update_flags,
           dealii::Quadrature<dim> const & quadrature) override
    {
      this->update_each = update_flags;

      dealii::UpdateFlags const flags = get_cell_update_flags(update_flags);

      create = [flags, quadrature](Base const & mapping) {
        return (mapping.*(&Access::get_data))(flags, quadrature);
      };

      for(auto const & internal_data : data)
        if(internal_data != nullptr)
          internal_data->reinit(flags, quadrature);
    }

    // creates the internal data of one mapping
    std::function<std::unique_ptr<InternalDataBase>(Base const &)> create;

    mutable std::vector<std::unique_ptr<InternalDataBase>> data;

    // index of the mapping used for the present cell
    mutable unsigned int active_index = dealii::numbers::invalid_unsigned_int;
  };

  dealii::UpdateFlags
  requires_update_flags(dealii::UpdateFlags const update_flags) const override
  {
    // The flags added by one mapping may require additional flags for another one.
    dealii::UpdateFlags flags = update_flags, previous_flags;
    do
    {
      previous_flags = flags;
      for(auto const & mapping : mappings)
        flags |= ((*mapping).*(&Access::requires_update_flags))(flags);
    } while(flags != previous_flags);
    return flags;
  }

  std::unique_ptr<InternalDataBase>
  get_data(dealii::UpdateFlags const       update_flags,
           dealii::Quadrature<dim> const & quadrature) const override
  {
    dealii::UpdateFlags const flags = get_cell_update_flags(update_flags);

    return create_internal_data(update_flags, [flags, quadrature](Base const & mapping) {
      return (mapping.*(&Access::get_data))(flags, quadrature);
    });
  }

  std::unique_ptr<InternalDataBase>
  get_face_data(dealii::UpdateFlags const                update_flags,
                dealii::hp::QCollection<dim - 1> const & quadrature) const override
  {
    typedef std::unique_ptr<InternalDataBase> (
      Base::*Function)(dealii::UpdateFlags const, dealii::hp::QCollection<dim - 1> const &) const;
    Function const function = &Access::get_face_data;

    return create_internal_data(update_flags,
                                [update_flags, quadrature, function](Base const & mapping) {
                                  return (mapping.*function)(update_flags, quadrature);
                                });
  }

  std::unique_ptr<InternalDataBase>
  get_subface_data(dealii::UpdateFlags const           update_flags,
                   dealii::Quadrature<dim - 1> const & quadrature) const override
  {
    return create_internal_data(update_flags, [update_flags, quadrature](Base const & mapping) {
      return (mapping.*(&Access::get_subface_data))(update_flags, quadrature);
    });
  }

  dealii::CellSimilarity::Similarity
  fill_fe_values(CellIterator const &                     cell,
                 dealii::CellSimilarity::Similarity const cell_similarity,
                 dealii::Quadrature<dim> const &          quadrature,
                 InternalDataBase const &                 internal_data,
                 MappingRelatedData &                     output_data) const override
  {
    unsigned int const previous_index = get_internal_data(internal_data).active_index;
    unsigned int const index          = set_active_index(cell, internal_data);

    return ((*mappings[index]).*
            (&Access::fill_fe_values))(cell,
                                       index == previous_index ? cell_similarity :
                                                                 dealii::CellSimilarity::none,
                                       quadrature,
                                       *get_internal_data(internal_data).data[index],
                                       output_data);
  }

  void
  fill_fe_face_values(CellIterator const &                     cell,
                      unsigned int const                       face_no,
                      dealii::hp::QCollection<dim - 1> const & quadrature,
                      InternalDataBase const &                 internal_data,
                      MappingRelatedData &                     output_data) const override
  {
    typedef void (Base::*Function)(CellIterator const &,
                                   unsigned int const,
                                   dealii::hp::QCollection<dim - 1> const &,
                                   InternalDataBase const &,
                                   MappingRelatedData &) const;
    Function const function = &Access::fill_fe_face_values;

    unsigned int const index = set_active_index(cell, internal_data);

    ((*mappings[index]).*function)(
      cell, face_no, quadrature, *get_internal_data(internal_data).data[index], output_data);
  }

  void
  fill_fe_subface_values(CellIterator const &                cell,
                         unsigned int const                  face_no,
                         unsigned int const                  subface_no,
                         dealii::Quadrature<dim - 1> const & quadrature,
                         InternalDataBase const &            internal_data,
                         MappingRelatedData &                output_data) const override
  {
    unsigned int const index = set_active_index(cell, internal_data);

    ((*mappings[index]).*
     (&Access::fill_fe_subface_values))(cell,
                                        face_no,
                                        subface_no,
                                        quadrature,
                                        *get_internal_data(internal_data).data[index],
                                        output_data);
  }

private:
  /**
   * Some mappings request the boundary forms also in the interior of cells,
   * where they are not defined, and other mappings do not ignore this request.
   */
  static dealii::UpdateFlags
  get_cell_update_flags(dealii::UpdateFlags const update_flags)
  {
    return static_cast<dealii::UpdateFlags>(
      static_cast<unsigned int>(update_flags) &
      ~static_cast<unsigned int>(dealii::update_boundary_forms | dealii::update_normal_vectors));
  }

  unsigned int
  get_index(CellIterator const & cell) const
  {
    dealii::ReferenceCell<dim> const reference_cell = cell->reference_cell();
    for(unsigned int i = 0; i < mappings.size(); ++i)
      if(mappings[i]->is_compatible_with(reference_cell))
        return i;

    AssertThrow(false, dealii::ExcMessage("There is no mapping for this type of cell."));
    return dealii::numbers::invalid_unsigned_int;
  }

  Base const &
  get_mapping(CellIterator const & cell) const
  {
    return *mappings[get_index(cell)];
  }

  std::unique_ptr<InternalDataBase>
  create_internal_data(
    dealii::UpdateFlags const                                              update_flags,
    std::function<std::unique_ptr<InternalDataBase>(Base const &)> const & create) const
  {
    auto data         = std::make_unique<InternalData>();
    data->update_each = update_flags;
    data->create      = create;
    data->data.resize(mappings.size());
    return data;
  }

  static InternalData const &
  get_internal_data(InternalDataBase const & internal_data)
  {
    return static_cast<InternalData const &>(internal_data);
  }

  unsigned int
  set_active_index(CellIterator const & cell, InternalDataBase const & internal_data) const
  {
    InternalData const & data = get_internal_data(internal_data);

    data.active_index = get_index(cell);
    if(data.data[data.active_index] == nullptr)
      data.data[data.active_index] = data.create(*mappings[data.active_index]);

    return data.active_index;
  }

  template<typename Input, typename Output>
  void
  do_transform(Input const &             input,
               dealii::MappingKind const kind,
               InternalDataBase const &  internal,
               Output const &            output) const
  {
    InternalData const & data = get_internal_data(internal);
    mappings[data.active_index]->transform(input, kind, *data.data[data.active_index], output);
  }

  std::vector<std::shared_ptr<Base const>> mappings;
};


/**
 * Same as dealii::get_default_linear_mapping(), but also available for meshes
 * with several types of cells.
 */
template<int dim>
dealii::Mapping<dim> const &
get_linear_mapping(dealii::Triangulation<dim> const & triangulation)
{
  if(triangulation.get_reference_cells().size() == 1)
    return dealii::get_default_linear_mapping(triangulation);

  static MixedMapping<dim> const mapping = []() {
    std::vector<dealii::ReferenceCell<dim>> reference_cells = {
      dealii::ReferenceCells::get_hypercube<dim>(), dealii::ReferenceCells::get_simplex<dim>()};
    if constexpr(dim == 3)
    {
      reference_cells.push_back(dealii::ReferenceCells::Wedge);
      reference_cells.push_back(dealii::ReferenceCells::Pyramid);
    }

    std::vector<std::shared_ptr<dealii::Mapping<dim> const>> mappings;
    for(auto const & reference_cell : reference_cells)
      mappings.push_back(reference_cell.template get_default_linear_mapping<dim>().clone());
    return MixedMapping<dim>(mappings);
  }();

  return mapping;
}
} // namespace ExaDG

#endif /* EXADG_GRID_MAPPING_MIXED_H_ */
