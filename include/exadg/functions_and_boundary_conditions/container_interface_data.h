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

#ifndef EXADG_FUNCTIONS_AND_BOUNDARY_CONDITIONS_CONTAINER_INTERFACE_DATA_H_
#define EXADG_FUNCTIONS_AND_BOUNDARY_CONDITIONS_CONTAINER_INTERFACE_DATA_H_

// deal.II
#include <deal.II/base/mpi.h>
#include <deal.II/base/tensor.h>
#include <deal.II/grid/cell_id.h>

// C/C++
#include <cstdint>
#include <map>
#include <tuple>
#include <utility>
#include <vector>

// ExaDG
#include <exadg/matrix_free/integrators.h>
#include <exadg/utilities/tensor_utilities.h>

namespace ExaDG
{
/**
 * A data structure storing quadrature point information for each quadrature point on boundary faces
 * of a given set of boundary IDs. The type of data stored for each q-point is dealii::Tensor<rank,
 * dim, number_type>.
 */
template<int rank, int dim, typename number_type>
class ContainerInterfaceData
{
public:
  typedef dealii::Tensor<rank, dim, number_type> data_type;
  using BinaryCellId = typename dealii::CellId::binary_type;
  using PointCellKey =
    std::tuple<BinaryCellId, unsigned int /* face_no */, unsigned int /* q */>;

private:
  static unsigned int const n_components = rank_to_n_components<rank, dim>();

  using SetBoundaryIDs = std::set<dealii::types::boundary_id>;

  using QuadIndex = unsigned int;

  using Id = std::tuple<unsigned int /* face */, unsigned int /* q */, unsigned int /* v */>;

  using MapVectorIndex = std::map<Id, dealii::types::global_dof_index>;

  using ArrayQuadraturePoints = std::vector<dealii::Point<dim>>;

  using ArraySolutionValues = std::vector<data_type>;

public:
  ContainerInterfaceData();

  template<typename Number>
  void
  setup(dealii::MatrixFree<dim, Number> const & matrix_free_,
        unsigned int const                      dof_index_,
        std::vector<QuadIndex> const &          quad_indices_,
        SetBoundaryIDs const &                  relevant_boundary_ids_)
  {
    quad_indices = quad_indices_;

    map_vector_index.clear();
    map_q_points.clear();
    map_solution.clear();

    for(auto const q_index : quad_indices)
    {
      // initialize maps
      map_vector_index.emplace(q_index, MapVectorIndex());
      map_q_points.emplace(q_index, ArrayQuadraturePoints());
      map_solution.emplace(q_index, ArraySolutionValues());

      MapVectorIndex &        map_index          = map_vector_index.find(q_index)->second;
      ArrayQuadraturePoints & array_q_points_dst = map_q_points.find(q_index)->second;
      ArraySolutionValues &   array_solution_dst = map_solution.find(q_index)->second;

      // create map "ID = {face, q, v} <-> vector_index" and fill array of quadrature points
      for(unsigned int face = matrix_free_.n_inner_face_batches();
          face < matrix_free_.n_inner_face_batches() + matrix_free_.n_boundary_face_batches();
          ++face)
      {
        // only consider relevant boundary IDs
        if(relevant_boundary_ids_.find(matrix_free_.get_boundary_id(face)) !=
           relevant_boundary_ids_.end())
        {
          FaceIntegrator<dim, n_components, Number> integrator(matrix_free_,
                                                               true /* is_interior_face */,
                                                               dof_index_,
                                                               q_index);
          integrator.reinit(face);

          for(unsigned int q = 0; q < integrator.n_q_points; ++q)
          {
            dealii::Point<dim, dealii::VectorizedArray<Number>> q_points =
              integrator.quadrature_point(q);

            for(unsigned int v = 0; v < dealii::VectorizedArray<Number>::size(); ++v)
            {
              dealii::Point<dim> q_point;
              for(unsigned int d = 0; d < dim; ++d)
                q_point[d] = q_points[d][v];

              Id const                              id    = std::make_tuple(face, q, v);
              dealii::types::global_dof_index const index = array_q_points_dst.size();
              map_index.emplace(id, index);
              array_q_points_dst.push_back(q_point);
            }
          }
        }
      }

      // set to correct size and default initialize
      array_solution_dst.resize(array_q_points_dst.size(), data_type());
    }
  }

  static unsigned int
  hash_cell_id_to_rank(BinaryCellId const & bin_id, unsigned int const n_procs)
  {
    std::uint64_t h = 14695981039346656037ULL;
    for(std::uint64_t const v : bin_id)
    {
      h ^= v;
      h *= 1099511628211ULL;
    }
    return static_cast<unsigned int>(h % std::max(1u, n_procs));
  }

  template<typename Number>
  void
  snapshot_before_amr(dealii::MatrixFree<dim, Number> const & matrix_free_,
                      SetBoundaryIDs const &                  relevant_boundary_ids_)
  {
    snapshot_point_keys.clear();
    snapshot_entries.clear();
    post_amr_point_keys.clear();

    for(auto const q_index : quad_indices)
    {
      auto & keys_vec    = snapshot_point_keys[q_index];
      auto & entries_map = snapshot_entries[q_index];

      auto const & array_q_pts = map_q_points[q_index];
      auto const & array_sol   = map_solution[q_index];
      keys_vec.resize(array_q_pts.size());

      unsigned int const n_q = matrix_free_.get_n_q_points_face(q_index);
      for(unsigned int face = matrix_free_.n_inner_face_batches();
          face < matrix_free_.n_inner_face_batches() + matrix_free_.n_boundary_face_batches();
          ++face)
      {
        if(relevant_boundary_ids_.find(matrix_free_.get_boundary_id(face)) ==
           relevant_boundary_ids_.end())
          continue;

        unsigned int const n_active = matrix_free_.n_active_entries_per_face_batch(face);
        AssertThrow(n_active > 0, dealii::ExcInternalError());
        auto const [cell0, face_no0] = matrix_free_.get_face_iterator(face, 0);
        BinaryCellId const bin0      = cell0->id().template to_binary<dim>();

        for(unsigned int q = 0; q < n_q; ++q)
        {
          PointCellKey const key0{bin0, face_no0, q};
          for(unsigned int v = 0; v < dealii::VectorizedArray<Number>::size(); ++v)
          {
            auto const idx = get_vector_index(q_index, face, q, v);
            if(v < n_active)
            {
              auto const [cell, face_no] = matrix_free_.get_face_iterator(face, v);
              PointCellKey const key{cell->id().template to_binary<dim>(), face_no, q};
              keys_vec[idx]    = key;
              entries_map[key] = std::make_pair(array_q_pts[idx], array_sol[idx]);
            }
            else
            {
              keys_vec[idx] = key0;
            }
          }
        }
      }
    }

    post_amr_point_keys = snapshot_point_keys;
  }

  template<typename Number>
  void
  rebind_after_amr(dealii::MatrixFree<dim, Number> const & matrix_free_,
                   unsigned int const                      dof_index_,
                   std::vector<QuadIndex> const &          quad_indices_,
                   SetBoundaryIDs const &                  relevant_boundary_ids_,
                   MPI_Comm const &                        mpi_comm)
  {
    (void)dof_index_;
    unsigned int const n_procs = dealii::Utilities::MPI::n_mpi_processes(mpi_comm);

    quad_indices = quad_indices_;
    map_vector_index.clear();
    map_q_points.clear();
    map_solution.clear();
    post_amr_point_keys.clear();

    using SavedValue = std::pair<dealii::Point<dim>, data_type>;
    using PushItem   = std::pair<PointCellKey, SavedValue>;
    using QueryItem  = std::pair<PointCellKey, unsigned int>;
    using ReplyItem  = std::pair<unsigned int, SavedValue>;

    for(auto const q_index : quad_indices)
    {
      // 1. Push pre-AMR (PointCellKey -> (q_point, solution)) to deterministic hash buckets
      std::map<unsigned int, std::vector<PushItem>> to_buckets;
      auto const snap_it = snapshot_entries.find(q_index);
      if(snap_it != snapshot_entries.end())
      {
        for(auto const & kv : snap_it->second)
        {
          unsigned int const b = hash_cell_id_to_rank(std::get<0>(kv.first), n_procs);
          to_buckets[b].push_back(kv);
        }
      }
      auto const from_owners = dealii::Utilities::MPI::some_to_some(mpi_comm, to_buckets);
      std::map<PointCellKey, SavedValue> bucket_store;
      for(auto const & rank_items : from_owners)
        for(auto const & item : rank_items.second)
          bucket_store[item.first] = item.second;

      // 2. Enumerate post-AMR boundary faces in exact (face, q, v) order and build queries
      MapVectorIndex &          map_index          = map_vector_index[q_index];
      ArrayQuadraturePoints &   array_q_points_dst = map_q_points[q_index];
      ArraySolutionValues &     array_solution_dst = map_solution[q_index];
      std::vector<PointCellKey> & new_keys         = post_amr_point_keys[q_index];

      std::map<unsigned int, std::vector<QueryItem>> queries_to_buckets;
      unsigned int const n_q = matrix_free_.get_n_q_points_face(q_index);
      for(unsigned int face = matrix_free_.n_inner_face_batches();
          face < matrix_free_.n_inner_face_batches() + matrix_free_.n_boundary_face_batches();
          ++face)
      {
        if(relevant_boundary_ids_.find(matrix_free_.get_boundary_id(face)) ==
           relevant_boundary_ids_.end())
          continue;

        unsigned int const n_active = matrix_free_.n_active_entries_per_face_batch(face);
        AssertThrow(n_active > 0, dealii::ExcInternalError());
        auto const [cell0, face_no0] = matrix_free_.get_face_iterator(face, 0);
        BinaryCellId const bin0      = cell0->id().template to_binary<dim>();

        for(unsigned int q = 0; q < n_q; ++q)
        {
          PointCellKey const key0{bin0, face_no0, q};
          for(unsigned int v = 0; v < dealii::VectorizedArray<Number>::size(); ++v)
          {
            unsigned int const index = static_cast<unsigned int>(new_keys.size());
            map_index.emplace(std::make_tuple(face, q, v), index);

            PointCellKey key = key0;
            if(v < n_active)
            {
              auto const [cell, face_no] = matrix_free_.get_face_iterator(face, v);
              key = PointCellKey{cell->id().template to_binary<dim>(), face_no, q};
            }
            new_keys.push_back(key);
            unsigned int const b = hash_cell_id_to_rank(std::get<0>(key), n_procs);
            queries_to_buckets[b].emplace_back(key, index);
          }
        }
      }

      auto const queries_at_buckets =
        dealii::Utilities::MPI::some_to_some(mpi_comm, queries_to_buckets);
      std::map<unsigned int, std::vector<ReplyItem>> replies_to_requesters;
      for(auto const & req : queries_at_buckets)
      {
        auto & out = replies_to_requesters[req.first];
        out.reserve(req.second.size());
        for(auto const & q_item : req.second)
        {
          auto const found = bucket_store.find(q_item.first);
          AssertThrow(found != bucket_store.end(),
                      dealii::ExcMessage(
                        "ContainerInterfaceData::rebind_after_amr failed to locate pre-AMR "
                        "interface quadrature point by CellId."));
          out.emplace_back(q_item.second, found->second);
        }
      }

      auto const replies = dealii::Utilities::MPI::some_to_some(mpi_comm, replies_to_requesters);
      array_q_points_dst.assign(new_keys.size(), dealii::Point<dim>());
      array_solution_dst.assign(new_keys.size(), data_type());
      for(auto const & rep_rank : replies)
        for(auto const & rep : rep_rank.second)
        {
          array_q_points_dst[rep.first] = rep.second.first;
          array_solution_dst[rep.first] = rep.second.second;
        }
    }
  }

  template<typename Number>
  void
  rebind_after_amr(dealii::MatrixFree<dim, Number> const & matrix_free_,
                   unsigned int const                      dof_index_,
                   SetBoundaryIDs const &                  relevant_boundary_ids_,
                   MPI_Comm const &                        mpi_comm)
  {
    std::vector<QuadIndex> const quad_indices_copy = quad_indices;
    rebind_after_amr(
      matrix_free_, dof_index_, quad_indices_copy, relevant_boundary_ids_, mpi_comm);
  }

  std::vector<PointCellKey> const &
  get_snapshot_point_keys(QuadIndex const q_index) const
  {
    return snapshot_point_keys.at(q_index);
  }

  std::vector<PointCellKey> const &
  get_post_amr_point_keys(QuadIndex const q_index) const
  {
    return post_amr_point_keys.at(q_index);
  }

  void
  clear_amr_snapshot()
  {
    snapshot_point_keys.clear();
    snapshot_entries.clear();
    post_amr_point_keys.clear();
  }

  std::vector<QuadIndex> const &
  get_quad_indices();

  ArrayQuadraturePoints &
  get_array_q_points(QuadIndex const & q_index);

  ArraySolutionValues &
  get_array_solution(QuadIndex const & q_index);

  data_type
  access_data_container(unsigned int const q_index,
                        unsigned int const face,
                        unsigned int const q,
                        unsigned int const v) const;

  /*
   * Returns the index of the point {face, q, v} in the arrays of quadrature
   * points and solution values for the quadrature index q_index.
   */
  dealii::types::global_dof_index
  get_vector_index(unsigned int const q_index,
                   unsigned int const face,
                   unsigned int const q,
                   unsigned int const v) const;

private:
  std::vector<QuadIndex> quad_indices;

  mutable std::map<QuadIndex, MapVectorIndex>        map_vector_index;
  mutable std::map<QuadIndex, ArrayQuadraturePoints> map_q_points;
  mutable std::map<QuadIndex, ArraySolutionValues>   map_solution;

  std::map<QuadIndex, std::vector<PointCellKey>>                                    snapshot_point_keys;
  std::map<QuadIndex, std::map<PointCellKey, std::pair<dealii::Point<dim>, data_type>>> snapshot_entries;
  std::map<QuadIndex, std::vector<PointCellKey>>                                    post_amr_point_keys;
};
} // namespace ExaDG

#endif /* EXADG_FUNCTIONS_AND_BOUNDARY_CONDITIONS_CONTAINER_INTERFACE_DATA_H_ */
