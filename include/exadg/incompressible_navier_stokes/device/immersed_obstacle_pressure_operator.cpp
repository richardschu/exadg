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

// C/C++
#include <array>
#include <map>
#include <memory>
#include <vector>

// deal.II
#include <deal.II/fe/fe_values.h>

// ExaDG
#include <exadg/incompressible_navier_stokes/device/immersed_obstacle_pressure_operator.h>
#include <exadg/matrix_free/portable/rank_group.h>
#include <exadg/utilities/profiler.h>

namespace ExaDG
{
namespace IncNS
{
namespace DeviceImplementation
{
namespace
{
/*
 * Values (and gradients) of shape functions in the quadrature points, stored once for all cells or
 * faces with the same key.
 */
class TableCollection
{
public:
  // number of the finite element, face, orientation, and subface
  typedef std::array<unsigned int, 4> Key;

  TableCollection(unsigned int const n_values) : n_values(n_values)
  {
  }

  /*
   * Returns the number of the table. `value(q, i, k)` is only called for new keys.
   */
  template<typename Function>
  unsigned int
  add(Key const &        key,
      unsigned int const n_q_points,
      unsigned int const n_shape_functions,
      Function const &   value)
  {
    auto const [iterator, is_new] = numbers.insert({key, tables.size()});
    if(is_new)
    {
      n_q_points_max        = std::max(n_q_points_max, n_q_points);
      n_shape_functions_max = std::max(n_shape_functions_max, n_shape_functions);

      tables.push_back({n_shape_functions, {}});
      for(unsigned int q = 0; q < n_q_points; ++q)
        for(unsigned int i = 0; i < n_shape_functions; ++i)
          for(unsigned int k = 0; k < n_values; ++k)
            tables.back().second.push_back(value(q, i, k));
    }
    return iterator->second;
  }

  // Returns the number of the first table of this rank.
  template<typename View>
  unsigned int
  copy_to_device(Portable::RankGroup const & group, View & view, std::string const & name) const
  {
    auto const [offset, n_tables] = group.get_offset_and_sum(tables.size());

    unsigned int const n_q = dealii::Utilities::MPI::max(n_q_points_max, group.get_communicator());
    unsigned int const n_i =
      dealii::Utilities::MPI::max(n_shape_functions_max, group.get_communicator());

    auto const host = Portable::create_shared_view(group, view, name, n_q, n_i, n_values, n_tables);
    for(unsigned int t = 0; t < tables.size(); ++t)
    {
      auto const & [n_shape_functions, values] = tables[t];
      for(unsigned int k = 0; k < values.size(); ++k)
        host(k / n_values / n_shape_functions,
             k / n_values % n_shape_functions,
             k % n_values,
             offset + t) = values[k];
    }
    host.copy_to_device(view);
    return offset;
  }

private:
  unsigned int const n_values;

  unsigned int n_shape_functions_max = 0, n_q_points_max = 0;

  std::vector<std::pair<unsigned int, std::vector<double>>> tables;
  std::map<Key, unsigned int>                               numbers;
};

/*
 * FEFaceValues and FESubfaceValues for all finite elements of a DoFHandler.
 */
template<int dim>
class FaceValues
{
public:
  typedef typename dealii::DoFHandler<dim>::cell_iterator Iterator;

  static constexpr unsigned int no_subface = dealii::numbers::invalid_unsigned_int;

  FaceValues(dealii::hp::MappingCollection<dim> const & mapping, unsigned int const n_q_points_1d)
    : mapping(mapping), n_q_points_1d(n_q_points_1d)
  {
  }

  dealii::FEFaceValuesBase<dim> const &
  reinit(Iterator const & cell, unsigned int const face, unsigned int const subface = no_subface)
  {
    if(subface == no_subface)
    {
      auto & values = get(faces, cell);
      values.reinit(cell, face);
      return values;
    }
    else
    {
      auto & values = get(subfaces, cell);
      values.reinit(cell, face, subface);
      return values;
    }
  }

private:
  template<typename Values>
  Values &
  get(std::map<unsigned int, std::unique_ptr<Values>> & all_values, Iterator const & cell) const
  {
    auto & values = all_values[cell->active_fe_index()];
    if(values == nullptr)
    {
      dealii::hp::QCollection<dim - 1> quadratures;
      for(unsigned int const f : cell->face_indices())
        quadratures.push_back(
          cell->reference_cell().face_reference_cell(f).get_gauss_type_quadrature(n_q_points_1d));

      values = std::make_unique<Values>(mapping[mapping.size() == 1 ? 0 : cell->active_fe_index()],
                                        cell->get_fe(),
                                        quadratures,
                                        dealii::update_values | dealii::update_JxW_values |
                                          dealii::update_normal_vectors |
                                          dealii::update_quadrature_points);
    }
    return *values;
  }

  dealii::hp::MappingCollection<dim> const & mapping;
  unsigned int const                         n_q_points_1d;

  std::map<unsigned int, std::unique_ptr<dealii::FEFaceValues<dim>>>    faces;
  std::map<unsigned int, std::unique_ptr<dealii::FESubfaceValues<dim>>> subfaces;
};

template<int dim>
struct FaceData
{
  unsigned int                        table_velocity = 0, table_pressure = 0, table_neighbor = 0;
  double                              weight_gradient = 0.5, weight_divergence = 0.5;
  std::vector<dealii::Tensor<1, dim>> normals;

  std::vector<dealii::types::global_dof_index> dof_indices_neighbor;
};

template<int dim, typename Number>
struct CellData
{
  unsigned int n_dofs_velocity = 0, table_velocity = 0, table_pressure = 0;

  // matrix of the batch of cells and position in the batch
  dealii::VectorizedArray<Number> const * matrix = nullptr;
  unsigned int                            lane   = 0;

  std::vector<dealii::Tensor<2, dim>>          inverse_jacobians;
  std::vector<dealii::types::global_dof_index> dof_indices;
  std::vector<FaceData<dim>>                   faces;
};
} // namespace

template<int dim, typename Number>
ImmersedObstaclePressureOperator<dim, Number>::ImmersedObstaclePressureOperator(
  dealii::MatrixFree<dim, Number> const &          matrix_free,
  dealii::AffineConstraints<Number> const &        constraints_pressure,
  ImmersedObstacleInverseMass<dim, Number> const & inverse_mass,
  Portable::GroupPartitioner const &               partitioner,
  Data const &                                     data)
  : matrix_free(matrix_free),
    constraints_pressure(constraints_pressure),
    inverse_mass(inverse_mass),
    partitioner(partitioner),
    data(data)
{
}

template<int dim, typename Number>
void
ImmersedObstaclePressureOperator<dim, Number>::update()
{
  if(version == inverse_mass.get_version())
    return;
  version = inverse_mass.get_version();

  ProfilerScope const scope("Setup obstacle pressure operator (GPU)");

  auto const & group   = partitioner.get_group();
  auto const & dof_u   = matrix_free.get_dof_handler(data.dof_index_velocity);
  auto const & dof_p   = matrix_free.get_dof_handler(data.dof_index_pressure);
  auto const & mapping = *matrix_free.get_mapping_info().mapping_collection;

  typedef FaceValues<dim>                 Faces;
  typedef typename Faces::Iterator        Iterator;
  typedef dealii::types::global_dof_index Index;

  Faces faces_u(mapping, data.n_q_points_1d), faces_p(mapping, data.n_q_points_1d),
    faces_neighbor(mapping, data.n_q_points_1d);

  TableCollection tables_cell_u(1 + dim), tables_cell_p(1 + dim), tables_face_u(1),
    tables_face_p(1);

  std::map<unsigned int, std::unique_ptr<dealii::FEValues<dim>>> cell_values;

  std::vector<CellData<dim, Number>> cells;

  Portable::ConstrainedDoFsBuilder<Number> builder(constraints_pressure, partitioner);

  auto const get_dof_indices = [&](Iterator const & cell) {
    std::vector<Index> result(cell->get_fe().n_dofs_per_cell());
    typename dealii::DoFHandler<dim>::active_cell_iterator(cell)->get_dof_indices(result);
    for(auto const index : result)
      builder.add(index);
    return result;
  };

  auto const get_key =
    [](Iterator const & cell, unsigned int const face, unsigned int const subface) {
      return TableCollection::Key{{cell->active_fe_index(),
                                   face,
                                   static_cast<unsigned int>(cell->combined_face_orientation(face)),
                                   subface}};
    };

  unsigned int n_faces_max = 0, n_q_points_max = 0, n_q_points_face_max = 0;

  for(auto const & [batch, matrix] : inverse_mass.get_matrices_difference())
  {
    auto const & numbering =
      matrix_free
        .get_shape_info(data.dof_index_velocity,
                        data.quad_index,
                        0,
                        matrix_free.get_cell_active_fe_index({batch, batch + 1},
                                                             data.dof_index_velocity))
        .lexicographic_numbering;

    for(unsigned int v = 0; v < matrix_free.n_active_entries_per_cell_batch(batch); ++v)
    {
      Iterator const cell_u = matrix_free.get_cell_iterator(batch, v, data.dof_index_velocity);
      Iterator const cell_p = cell_u->as_dof_handler_iterator(dof_p);

      auto const & fe_u = cell_u->get_fe();
      auto const & fe_p = cell_p->get_fe();

      unsigned int const n_dofs_u = fe_u.n_dofs_per_cell() / dim, n_dofs_p = fe_p.n_dofs_per_cell();

      bool is_partly_covered = false;
      for(unsigned int i = 0; i < n_dofs_u * n_dofs_u; ++i)
        is_partly_covered = is_partly_covered or matrix[i][v] != Number(0.0);
      if(not is_partly_covered)
        continue;

      CellData<dim, Number> cell_data;
      cell_data.n_dofs_velocity = n_dofs_u;
      cell_data.matrix          = matrix;
      cell_data.lane            = v;
      cell_data.dof_indices     = get_dof_indices(cell_p);

      // cell
      unsigned int const fe_index = cell_u->active_fe_index();
      auto const &       quadrature =
        matrix_free.get_quadrature(data.quad_index, dof_u.has_hp_capabilities() ? fe_index : 0);

      auto & values = cell_values[fe_index];
      if(values == nullptr)
        values =
          std::make_unique<dealii::FEValues<dim>>(mapping[mapping.size() == 1 ? 0 : fe_index],
                                                  fe_p,
                                                  quadrature,
                                                  dealii::update_inverse_jacobians |
                                                    dealii::update_JxW_values);
      values->reinit(cell_p);
      for(unsigned int const q : values->quadrature_point_indices())
        cell_data.inverse_jacobians.push_back(dealii::Tensor<2, dim>(values->inverse_jacobian(q)) *
                                              values->JxW(q));
      n_q_points_max = std::max(n_q_points_max, quadrature.size());

      TableCollection::Key const key{{fe_index, 0, 0, 0}};
      cell_data.table_velocity = tables_cell_u.add(
        key, quadrature.size(), n_dofs_u, [&](auto const q, auto const i, auto const k) {
          auto const & point = quadrature.point(q);
          return k == 0 ? fe_u.shape_value_component(numbering[i], point, 0) :
                          fe_u.shape_grad_component(numbering[i], point, 0)[k - 1];
        });
      cell_data.table_pressure = tables_cell_p.add(
        key, quadrature.size(), n_dofs_p, [&](auto const q, auto const i, auto const k) {
          auto const & point = quadrature.point(q);
          return k == 0 ? fe_p.shape_value(i, point) : fe_p.shape_grad(i, point)[k - 1];
        });

      // faces, `f_neighbor` and `subface_neighbor` describe the same face seen from the neighbor
      auto const add_face = [&](unsigned int const f,
                                unsigned int const subface,
                                Iterator const *   neighbor,
                                unsigned int const f_neighbor,
                                unsigned int const subface_neighbor) {
        FaceData<dim> face;

        auto const &       values_p = faces_p.reinit(cell_p, f, subface);
        unsigned int const n_q      = values_p.n_quadrature_points;
        for(unsigned int q = 0; q < n_q; ++q)
          face.normals.push_back(values_p.normal_vector(q) * values_p.JxW(q));
        n_q_points_face_max = std::max(n_q_points_face_max, n_q);

        auto const get_value = [](auto const & fe_values) {
          return [&fe_values](auto const q, auto const i, auto const) {
            return fe_values.shape_value(i, q);
          };
        };
        auto const key      = get_key(cell_p, f, subface);
        face.table_pressure = tables_face_p.add(key, n_q, n_dofs_p, get_value(values_p));

        dealii::FEFaceValuesBase<dim> const * values_u = nullptr;
        face.table_velocity =
          tables_face_u.add(key, n_q, n_dofs_u, [&](auto const q, auto const i, auto const) {
            if(values_u == nullptr)
              values_u = &faces_u.reinit(cell_u, f, subface);
            return values_u->shape_value_component(numbering[i], q, 0);
          });

        if(neighbor == nullptr)
        {
          auto const id     = cell_p->face(f)->boundary_id();
          auto const type_p = data.boundary_descriptor->pressure->get_boundary_type(id);
          auto const type_u = data.boundary_descriptor->velocity->get_boundary_type(id);

          face.weight_gradient =
            data.gradient_uses_boundary_data and type_p == BoundaryTypeP::Dirichlet ? 0.0 : 1.0;
          face.weight_divergence =
            data.divergence_uses_boundary_data and type_u != BoundaryTypeU::Neumann ? 0.0 : 1.0;
        }
        else
        {
          auto const & values_neighbor =
            faces_neighbor.reinit(*neighbor, f_neighbor, subface_neighbor);
          AssertThrow(values_neighbor.n_quadrature_points == n_q, dealii::ExcInternalError());
          // Hanging nodes: the two sides of curved faces may not match exactly. The geometry is
          // taken from the smaller cell as in MatrixFree.
          if(subface != Faces::no_subface)
            for(unsigned int q = 0; q < n_q; ++q)
              face.normals[q] = -values_neighbor.normal_vector(q) * values_neighbor.JxW(q);

          // same order of the quadrature points on both sides
          if(not(cell_p->has_periodic_neighbor(f)))
            for(unsigned int q = 0; q < n_q; ++q)
              for(unsigned int r = 0; r < n_q; ++r)
                Assert(values_neighbor.quadrature_point(q).distance(values_p.quadrature_point(q)) <=
                         values_neighbor.quadrature_point(r).distance(values_p.quadrature_point(q)),
                       dealii::ExcInternalError());

          face.table_neighbor = tables_face_p.add(get_key(*neighbor, f_neighbor, subface_neighbor),
                                                  n_q,
                                                  (*neighbor)->get_fe().n_dofs_per_cell(),
                                                  get_value(values_neighbor));
          face.dof_indices_neighbor = get_dof_indices(*neighbor);
        }
        cell_data.faces.push_back(face);
      };

      for(unsigned int const f : cell_p->face_indices())
      {
        bool const         is_periodic = cell_p->has_periodic_neighbor(f);
        unsigned int const none        = Faces::no_subface;

        if(cell_p->at_boundary(f) and not is_periodic)
        {
          add_face(f, none, nullptr, 0, none);
          continue;
        }

        Iterator const neighbor = cell_p->neighbor_or_periodic_neighbor(f);
        if(is_periodic)
        {
          AssertThrow(neighbor->is_active() and neighbor->level() == cell_p->level(),
                      dealii::ExcMessage("Not implemented."));
          add_face(f, none, &neighbor, cell_p->periodic_neighbor_face_no(f), none);
        }
        else if(neighbor->has_children())
        {
          for(unsigned int s = 0; s < cell_p->face(f)->n_active_descendants(); ++s)
          {
            Iterator const child = cell_p->neighbor_child_on_subface(f, s);
            add_face(f, s, &child, cell_p->neighbor_of_neighbor(f), none);
          }
        }
        else if(cell_p->neighbor_is_coarser(f))
        {
          auto const [f_neighbor, subface] = cell_p->neighbor_of_coarser_neighbor(f);
          add_face(f, none, &neighbor, f_neighbor, subface);
        }
        else
        {
          add_face(f, none, &neighbor, cell_p->neighbor_of_neighbor(f), none);
        }
      }

      n_faces_max = std::max(n_faces_max, static_cast<unsigned int>(cell_data.faces.size()));
      cells.push_back(std::move(cell_data));
    }
  }

  constrained_dofs = builder.finalize();

  unsigned int const offset_cell_u =
    tables_cell_u.copy_to_device(group, shapes_cell_velocity, "obstacle_shapes_cell_velocity");
  unsigned int const offset_cell_p =
    tables_cell_p.copy_to_device(group, shapes_cell_pressure, "obstacle_shapes_cell_pressure");
  unsigned int const offset_face_u =
    tables_face_u.copy_to_device(group, shapes_face_velocity, "obstacle_shapes_face_velocity");
  unsigned int const offset_face_p =
    tables_face_p.copy_to_device(group, shapes_face_pressure, "obstacle_shapes_face_pressure");

  // copy data to the device
  auto const maximum = [&](unsigned int const value) {
    return dealii::Utilities::MPI::max(value, group.get_communicator());
  };
  unsigned int const n_dofs_u_max = dof_u.get_fe_collection().max_dofs_per_cell() / dim;
  unsigned int const n_dofs_p_max = dof_p.get_fe_collection().max_dofs_per_cell();
  n_q_points_max                  = maximum(n_q_points_max);
  n_faces_max                     = maximum(n_faces_max);
  n_q_points_face_max             = maximum(n_q_points_face_max);

  auto const [offset, n_cells] = group.get_offset_and_sum(cells.size());

  auto const create = [&](auto & view, std::string const & name, auto const... sizes) {
    return Portable::create_shared_view(group, view, "obstacle_pressure_" + name, sizes...);
  };
  auto const sizes_cell_host   = create(sizes_cell, "sizes_cell", n_cells, 4u);
  auto const sizes_face_host   = create(sizes_face, "sizes_face", n_cells, n_faces_max, 2u);
  auto const weights_face_host = create(weights_face, "weights_face", n_cells, n_faces_max, 2u);
  auto const indices_host      = create(indices, "indices", n_cells, 1 + n_faces_max, n_dofs_p_max);
  auto const matrices_host     = create(matrices, "matrices", n_cells, n_dofs_u_max, n_dofs_u_max);
  auto const jacobians_host    = create(inverse_jacobians,
                                     "inverse_jacobians",
                                     n_cells,
                                     n_q_points_max,
                                     static_cast<unsigned int>(dim),
                                     static_cast<unsigned int>(dim));
  auto const normals_host      = create(
    normals, "normals", n_cells, n_faces_max, n_q_points_face_max, static_cast<unsigned int>(dim));
  auto const tables_cell_host = create(tables_cell, "tables_cell", n_cells, 2u);
  auto const tables_face_host = create(tables_face, "tables_face", n_cells, n_faces_max, 3u);

  for(unsigned int i = 0; i < cells.size(); ++i)
  {
    CellData<dim, Number> const & cell     = cells[i];
    unsigned int const            c        = offset + i;
    unsigned int const            n_dofs_u = cell.n_dofs_velocity;

    sizes_cell_host(c, 0) = n_dofs_u;
    sizes_cell_host(c, 1) = cell.dof_indices.size();
    sizes_cell_host(c, 2) = cell.inverse_jacobians.size();
    sizes_cell_host(c, 3) = cell.faces.size();

    tables_cell_host(c, 0) = offset_cell_u + cell.table_velocity;
    tables_cell_host(c, 1) = offset_cell_p + cell.table_pressure;

    for(unsigned int k = 0; k < n_dofs_u; ++k)
      for(unsigned int l = 0; l < n_dofs_u; ++l)
        matrices_host(c, k, l) = cell.matrix[k * n_dofs_u + l][cell.lane];

    for(unsigned int q = 0; q < cell.inverse_jacobians.size(); ++q)
      for(unsigned int d = 0; d < dim; ++d)
        for(unsigned int e = 0; e < dim; ++e)
          jacobians_host(c, q, d, e) = cell.inverse_jacobians[q][d][e];

    for(unsigned int j = 0; j < cell.dof_indices.size(); ++j)
      indices_host(c, 0, j) = builder.get_index(cell.dof_indices[j]);

    for(unsigned int f = 0; f < cell.faces.size(); ++f)
    {
      FaceData<dim> const & face = cell.faces[f];

      sizes_face_host(c, f, 0)   = face.normals.size();
      sizes_face_host(c, f, 1)   = face.dof_indices_neighbor.size();
      weights_face_host(c, f, 0) = face.weight_gradient;
      weights_face_host(c, f, 1) = face.weight_divergence;
      tables_face_host(c, f, 0)  = offset_face_u + face.table_velocity;
      tables_face_host(c, f, 1)  = offset_face_p + face.table_pressure;
      tables_face_host(c, f, 2)  = offset_face_p + face.table_neighbor;

      for(unsigned int q = 0; q < face.normals.size(); ++q)
        for(unsigned int d = 0; d < dim; ++d)
          normals_host(c, f, q, d) = face.normals[q][d];
      for(unsigned int j = 0; j < face.dof_indices_neighbor.size(); ++j)
        indices_host(c, 1 + f, j) = builder.get_index(face.dof_indices_neighbor[j]);
    }
  }

  sizes_cell_host.copy_to_device(sizes_cell);
  sizes_face_host.copy_to_device(sizes_face);
  weights_face_host.copy_to_device(weights_face);
  indices_host.copy_to_device(indices);
  matrices_host.copy_to_device(matrices);
  jacobians_host.copy_to_device(inverse_jacobians);
  normals_host.copy_to_device(normals);
  tables_cell_host.copy_to_device(tables_cell);
  tables_face_host.copy_to_device(tables_face);
}

template<int dim, typename Number>
void
ImmersedObstaclePressureOperator<dim, Number>::vmult_add(VectorType &       dst,
                                                         VectorType const & src) const
{
  unsigned int const n_cells = matrices.extent(0);
  if(n_cells == 0)
    return;

  Number const * src_values = src.get_values();
  Number *       dst_values = dst.get_values();

  Portable::ConstrainedDoFs<Number> const dofs = constrained_dofs;

  auto const sizes_cell   = this->sizes_cell;
  auto const sizes_face   = this->sizes_face;
  auto const weights_face = this->weights_face;
  auto const indices      = this->indices;
  auto const matrices     = this->matrices;
  auto const jacobians    = this->inverse_jacobians;
  auto const normals      = this->normals;
  auto const tables_cell  = this->tables_cell;
  auto const tables_face  = this->tables_face;
  auto const cell_u       = this->shapes_cell_velocity;
  auto const cell_p       = this->shapes_cell_pressure;
  auto const face_u       = this->shapes_face_velocity;
  auto const face_p       = this->shapes_face_pressure;

  int const n_u = matrices.extent(1), n_p = indices.extent(2), n_q = jacobians.extent(1),
            n_faces = normals.extent(1), n_q_face = normals.extent(2);

  typedef Kokkos::TeamPolicy<ExecutionSpace>                             TeamPolicy;
  typedef typename TeamPolicy::member_type                               Member;
  typedef typename ExecutionSpace::scratch_memory_space                  ScratchSpace;
  typedef Kokkos::View<Number **, ScratchSpace, Kokkos::MemoryUnmanaged> Scratch;

  std::size_t const scratch_size =
    Scratch::shmem_size(n_p, 1 + n_faces) + 2 * Scratch::shmem_size(n_u, dim) +
    Scratch::shmem_size(n_q, dim) + Scratch::shmem_size(n_q_face, n_faces);

  // The team size chosen automatically by Kokkos is slow on NVIDIA GPUs.
  bool constexpr is_device =
    not(std::is_same_v<Kokkos::DefaultExecutionSpace, Kokkos::DefaultHostExecutionSpace>);
  TeamPolicy policy = is_device ? TeamPolicy(n_cells, 32) : TeamPolicy(n_cells, Kokkos::AUTO);
  policy.set_scratch_size(0, Kokkos::PerTeam(scratch_size));

  Kokkos::parallel_for(
    "ExaDG::IncNS::ImmersedObstaclePressureOperator::vmult_add",
    policy,
    KOKKOS_LAMBDA(Member const & team) {
      int const c = team.league_rank();

      int const nu = sizes_cell(c, 0), np = sizes_cell(c, 1), nq = sizes_cell(c, 2),
                nf = sizes_cell(c, 3);
      int const tu = tables_cell(c, 0), tp = tables_cell(c, 1);

      Scratch pressure(team.team_scratch(0), n_p, 1 + n_faces);
      Scratch gradient(team.team_scratch(0), n_u, dim);
      Scratch velocity(team.team_scratch(0), n_u, dim);
      Scratch values(team.team_scratch(0), n_q, dim);
      Scratch traces(team.team_scratch(0), n_q_face, n_faces);

      // degrees of freedom of the cell and its neighbors
      Kokkos::parallel_for(Kokkos::TeamThreadRange(team, n_p * (1 + nf)), [&](int const k) {
        int const j = k % n_p, s = k / n_p;
        int const n = s == 0 ? np : static_cast<int>(sizes_face(c, s - 1, 1));
        if(j < n)
          pressure(j, s) = dofs.read(src_values, indices(c, s, j));
      });
      team.team_barrier();

      // pressure in the quadrature points
      Kokkos::parallel_for(Kokkos::TeamThreadRange(team, nq), [&](int const q) {
        Number sum = 0.0;
        for(int j = 0; j < np; ++j)
          sum += cell_p(q, j, 0, tp) * pressure(j, 0);
        values(q, 0) = sum;
      });
      Kokkos::parallel_for(Kokkos::TeamThreadRange(team, n_q_face * nf), [&](int const k) {
        int const q = k % n_q_face, f = k / n_q_face;
        if(q >= static_cast<int>(sizes_face(c, f, 0)))
          return;
        int const t = tables_face(c, f, 1), t_neighbor = tables_face(c, f, 2),
                  n_neighbor = sizes_face(c, f, 1);
        Number sum = 0.0, sum_neighbor = 0.0;
        for(int j = 0; j < np; ++j)
          sum += face_p(q, j, 0, t) * pressure(j, 0);
        for(int j = 0; j < n_neighbor; ++j)
          sum_neighbor += face_p(q, j, 0, t_neighbor) * pressure(j, 1 + f);
        traces(q, f) = weights_face(c, f, 0) * sum + Number(0.5) * sum_neighbor;
      });
      team.team_barrier();

      // weak form of the pressure gradient
      Kokkos::parallel_for(Kokkos::TeamThreadRange(team, nu * dim), [&](int const k) {
        int const i = k % nu, d = k / nu;
        Number    sum = 0.0;
        for(int e = 0; e < dim; ++e)
          for(int q = 0; q < nq; ++q)
            sum -= cell_u(q, i, 1 + e, tu) * jacobians(c, q, e, d) * values(q, 0);
        for(int f = 0; f < nf; ++f)
        {
          int const t = tables_face(c, f, 0), n = sizes_face(c, f, 0);
          for(int q = 0; q < n; ++q)
            sum += face_u(q, i, 0, t) * normals(c, f, q, d) * traces(q, f);
        }
        gradient(i, d) = sum;
      });
      team.team_barrier();

      Kokkos::parallel_for(Kokkos::TeamThreadRange(team, nu * dim), [&](int const k) {
        int const i = k % nu, d = k / nu;
        Number    sum = 0.0;
        for(int j = 0; j < nu; ++j)
          sum += matrices(c, i, j) * gradient(j, d);
        velocity(i, d) = sum;
      });
      team.team_barrier();

      // velocity in the quadrature points, in reference directions in the cell and in normal
      // direction on the faces
      Kokkos::parallel_for(Kokkos::TeamThreadRange(team, nq), [&](int const q) {
        Number u[dim];
        for(int d = 0; d < dim; ++d)
        {
          u[d] = 0.0;
          for(int i = 0; i < nu; ++i)
            u[d] += cell_u(q, i, 0, tu) * velocity(i, d);
        }
        for(int e = 0; e < dim; ++e)
        {
          Number sum = 0.0;
          for(int d = 0; d < dim; ++d)
            sum += jacobians(c, q, e, d) * u[d];
          values(q, e) = sum;
        }
      });
      Kokkos::parallel_for(Kokkos::TeamThreadRange(team, n_q_face * nf), [&](int const k) {
        int const q = k % n_q_face, f = k / n_q_face;
        if(q >= static_cast<int>(sizes_face(c, f, 0)))
          return;
        int const t   = tables_face(c, f, 0);
        Number    sum = 0.0;
        for(int d = 0; d < dim; ++d)
        {
          Number u = 0.0;
          for(int i = 0; i < nu; ++i)
            u += face_u(q, i, 0, t) * velocity(i, d);
          sum += normals(c, f, q, d) * u;
        }
        traces(q, f) = sum;
      });
      team.team_barrier();

      // weak form of the velocity divergence, multiplied by -1
      Kokkos::parallel_for(Kokkos::TeamThreadRange(team, np), [&](int const j) {
        Number sum = 0.0;
        for(int e = 0; e < dim; ++e)
          for(int q = 0; q < nq; ++q)
            sum += cell_p(q, j, 1 + e, tp) * values(q, e);
        for(int f = 0; f < nf; ++f)
        {
          int const t = tables_face(c, f, 1), n = sizes_face(c, f, 0);
          Number    sum_face = 0.0;
          for(int q = 0; q < n; ++q)
            sum_face += face_p(q, j, 0, t) * traces(q, f);
          sum -= weights_face(c, f, 1) * sum_face;
        }
        dofs.add(dst_values, indices(c, 0, j), sum);
      });
      Kokkos::parallel_for(Kokkos::TeamThreadRange(team, n_p * nf), [&](int const k) {
        int const j = k % n_p, f = k / n_p;
        if(j >= static_cast<int>(sizes_face(c, f, 1)))
          return;
        int const t = tables_face(c, f, 2), n = sizes_face(c, f, 0);
        Number    sum = 0.0;
        for(int q = 0; q < n; ++q)
          sum += face_p(q, j, 0, t) * traces(q, f);
        dofs.add(dst_values, indices(c, 1 + f, j), Number(0.5) * sum);
      });
    });
  Kokkos::fence();
}

template class ImmersedObstaclePressureOperator<2, float>;
template class ImmersedObstaclePressureOperator<2, double>;

template class ImmersedObstaclePressureOperator<3, float>;
template class ImmersedObstaclePressureOperator<3, double>;

} // namespace DeviceImplementation
} // namespace IncNS
} // namespace ExaDG
