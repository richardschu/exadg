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

#ifndef EXADG_TIME_INTEGRATION_RESTART_H_
#define EXADG_TIME_INTEGRATION_RESTART_H_

// C/C++
#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <map>
#include <set>
#include <utility>
#include <vector>

// deal.II
#include <deal.II/base/mpi.h>
#include <deal.II/base/mpi_large_count.h>
#include <deal.II/distributed/fully_distributed_tria.h>
#include <deal.II/distributed/tria.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/fe_poly_tensor.h>
#include <deal.II/fe/fe_tools.h>
#include <deal.II/grid/cell_id.h>
#include <deal.II/grid/tria.h>
#include <deal.II/lac/la_parallel_block_vector.h>
#include <deal.II/lac/la_parallel_vector.h>
#include <deal.II/numerics/solution_transfer.h>

// ExaDG
#include <exadg/grid/grid_utilities.h>
#include <exadg/grid/mapping_dof_vector.h>
#include <exadg/time_integration/json_metadata.h>
#include <exadg/time_integration/restart_data.h>
#include <exadg/utilities/create_directories.h>

namespace ExaDG
{
inline std::string
generate_restart_filename(std::string const & name)
{
  // Filename does not incorporate rank information, files in-/output with single rank only. The
  // restart header is a human-readable JSON file.
  std::string const filename = name + ".restart.json";

  return filename;
}

inline void
rename_old_restart_files(std::string const & filename, unsigned int const n_snapshots_keep)
{
  // Store `n_snapshots_keep` snapshots and rename existing ones from back to front, automatically
  // overwriting last one.
  for(int i = n_snapshots_keep - 2; i >= 0; --i)
  {
    // From most current to first old snapshop, the naming convention changes.
    std::string const from = i == 0 ? filename : filename + ".old." + std::to_string(i);
    std::string const to   = filename + ".old." + std::to_string(i + 1);

    std::ifstream ifile(from.c_str());
    if((bool)ifile) // rename only if file already exists
    {
      int const error = rename(from.c_str(), to.c_str());

      AssertThrow(error == 0, dealii::ExcMessage("Can not rename file: " + from + " -> " + to));
    }
  }
}

/**
 * Description written into the header of the restart files of time integrators.
 */
inline std::string
restart_header_description()
{
  return "ExaDG restart header: state of the time integrator at the time the restart was "
         "written. The solution vectors are stored in binary form together with the "
         "triangulation in the files <filename>.triangulation*, the discretization they were "
         "written with in <filename>.deserialization_parameters.json.";
}

/**
 * Write a JSON metadata file. Call with a single process only.
 */
inline void
write_restart_file(JsonMetadata const & metadata, std::string const & filename)
{
  metadata.write(filename);
}

/**
 * Read a JSON metadata file with process 0 and broadcast it to all processes.
 */
inline JsonMetadata
read_json_metadata(MPI_Comm const & mpi_comm, std::string const & filename)
{
  std::string content;
  if(dealii::Utilities::MPI::this_mpi_process(mpi_comm) == 0)
    content = JsonMetadata::read(filename).to_string();

  content = dealii::Utilities::MPI::broadcast(mpi_comm, content, 0);

  return JsonMetadata::from_string(content);
}

/**
 * Read the time a restart was written at from the restart header of a time integrator.
 */
inline double
read_restart_time(MPI_Comm const & mpi_comm, RestartData const & restart_data)
{
  std::string const filename =
    restart_data.directory + generate_restart_filename(restart_data.filename);

  return read_json_metadata(mpi_comm, filename).get_double("time");
}

template<typename VectorType>
inline void
print_vector_l2_norm(VectorType const & vector)
{
  double const l2_norm = vector.l2_norm();
  // Using `MPI_COMM_WORLD` as we might run on a sub-communicator with joined MPI processes.
  if(dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0)
  {
    std::cout << "    vector global l2 norm: " << std::scientific << std::setprecision(8)
              << std::setw(20) << l2_norm << "\n";
  }
}

/** Utility function to convert a vector of block vector pointers into a
 * vector of vectors of `VectorType` pointers, where all vectors from each
 * individual block are summarized in a std::vector.
 * This is useful for solution transfer and serialization.
 */
template<typename VectorType, typename BlockVectorType>
std::vector<std::vector<VectorType *>>
get_vectors_per_block(std::vector<BlockVectorType *> const & block_vectors)
{
  unsigned int const n_blocks = block_vectors.at(0)->n_blocks();
  for(unsigned int i = 0; i < block_vectors.size(); ++i)
  {
    AssertThrow(block_vectors[i]->n_blocks() == n_blocks,
                dealii::ExcMessage("Provided number of blocks per "
                                   "BlockVector must be equal."));
  }

  std::vector<std::vector<VectorType *>> vectors_per_block;
  for(unsigned int i = 0; i < n_blocks; ++i)
  {
    std::vector<VectorType *> vectors;
    for(unsigned int j = 0; j < block_vectors.size(); ++j)
    {
      vectors.push_back(&block_vectors[j]->block(i));
    }
    vectors_per_block.push_back(vectors);
  }

  return vectors_per_block;
}

/** Utility function to setup a `BlockVector` given a vector
 * of `DoFHandlers` only containing owned DoFs. This can be used
 * in combination with `get_vectors_per_block()` to obtain vectors
 * of VectorType pointers as required for `dealii::SolutionTransfer`.
 */
template<int dim, typename BlockVectorType>
std::vector<BlockVectorType>
get_block_vectors_from_dof_handlers(
  unsigned int const                                        n_vectors,
  std::vector<dealii::DoFHandler<dim, dim> const *> const & dof_handlers)
{
  unsigned int const n_blocks = dof_handlers.size();

  // Setup first `BlockVector`
  BlockVectorType block_vector(n_blocks);
  for(unsigned int i = 0; i < n_blocks; ++i)
  {
    block_vector.block(i).reinit(dof_handlers[i]->locally_owned_dofs(),
                                 dof_handlers[i]->get_mpi_communicator());
  }
  block_vector.collect_sizes();

  std::vector<BlockVectorType> block_vectors(n_vectors, block_vector);

  return block_vectors;
}

template<typename VectorType>
std::vector<bool>
get_ghost_state(std::vector<VectorType *> const & vectors)
{
  std::vector<bool> has_ghost_elements(vectors.size());
  for(unsigned int i = 0; i < has_ghost_elements.size(); ++i)
  {
    has_ghost_elements[i] = vectors[i]->has_ghost_elements();
  }
  return has_ghost_elements;
}

template<typename VectorType>
void
set_ghost_state(std::vector<VectorType *> const & vectors,
                std::vector<bool> const &         had_ghost_elements)
{
  AssertThrow(vectors.size() == had_ghost_elements.size(),
              dealii::ExcMessage("Vector sizes do not match."));

  for(unsigned int i = 0; i < had_ghost_elements.size(); ++i)
  {
    if(had_ghost_elements[i])
    {
      vectors[i]->update_ghost_values();
    }
    else
    {
      vectors[i]->zero_out_ghost_values();
    }
  }
}

/**
 * Filename of the deserialization parameters, see `write_deserialization_parameters()`.
 */
inline std::string
generate_deserialization_parameters_filename(RestartData const & restart_data)
{
  return restart_data.directory + restart_data.filename + ".deserialization_parameters.json";
}

/**
 * Utility function to write the parameters a discretization is serialized with. This is to recover
 * the parameters when deserializing. The file is human-readable JSON.
 */
inline void
write_deserialization_parameters(MPI_Comm const &                  mpi_comm,
                                 RestartData const &               restart_data,
                                 DeserializationParameters const & parameters)
{
  // Create folder if not existent.
  create_directories(restart_data.directory, mpi_comm);

  std::string const filename = generate_deserialization_parameters_filename(restart_data);

  // Write the parameters with a single processor.
  if(dealii::Utilities::MPI::this_mpi_process(mpi_comm) == 0)
  {
    // Serialization only creates a single file, move with one process only.
    rename_old_restart_files(filename, restart_data.n_snapshots_keep);

    JsonMetadata metadata(
      "ExaDG deserialization parameters: discretization the vectors in "
      "<filename>.triangulation* were serialized with. Degrees and vector counts that do not "
      "apply to the solver are 'invalid'.");
    metadata.put("degree", parameters.degree);
    metadata.put("degree_u", parameters.degree_u);
    metadata.put("degree_p", parameters.degree_p);
    metadata.put("mapping_degree", parameters.mapping_degree);
    metadata.put("consider_mapping_write", parameters.consider_mapping_write);
    metadata.put("triangulation_type", parameters.triangulation_type);
    metadata.put("spatial_discretization", parameters.spatial_discretization);
    metadata.put("n_vectors_u", parameters.n_vectors_u);
    metadata.put("n_vectors_p", parameters.n_vectors_p);
    metadata.write(filename);
  }
}

/**
 * Utility function to read the parameters a discretization is serialized with. This is to recover
 * the parameters when deserializing.
 */
inline DeserializationParameters
read_deserialization_parameters(MPI_Comm const & mpi_comm, RestartData const & restart_data)
{
  JsonMetadata const metadata =
    read_json_metadata(mpi_comm, generate_deserialization_parameters_filename(restart_data));

  DeserializationParameters parameters;
  parameters.degree                 = metadata.get_integer<unsigned int>("degree");
  parameters.degree_u               = metadata.get_integer<unsigned int>("degree_u");
  parameters.degree_p               = metadata.get_integer<unsigned int>("degree_p");
  parameters.mapping_degree         = metadata.get_integer<unsigned int>("mapping_degree");
  parameters.consider_mapping_write = metadata.get_bool("consider_mapping_write");
  parameters.triangulation_type     = metadata.get_enum<TriangulationType>("triangulation_type");
  parameters.spatial_discretization =
    metadata.get_enum<IncNS::SpatialDiscretization>("spatial_discretization");
  parameters.n_vectors_u = metadata.get_integer<unsigned int>("n_vectors_u");
  parameters.n_vectors_p = metadata.get_integer<unsigned int>("n_vectors_p");

  return parameters;
}

/*
 * Utility function to check if mapping is correctly treated in de-/serialization. This is to
 * provide easier to interpret error messages on ExaDG level in case the number of DoF vectors
 * mismatches. This might be due to the mapping being described as a displacement vector, which
 * might also be de-/serialized, while we have to deserialize exactly what we serialized.
 */
inline void
check_mapping_deserialization(bool const consider_mapping_read_source,
                              bool const consider_mapping_write_as_serialized)
{
  if(consider_mapping_read_source)
  {
    if(consider_mapping_write_as_serialized == false)
    {
      AssertThrow(false,
                  dealii::ExcMessage(
                    "Mapping was not considered when writing the restart data, but shall "
                    "be considered when reading the restart data. This is not supported."));
    }
  }
  else
  {
    if(consider_mapping_write_as_serialized == true)
    {
      AssertThrow(false,
                  dealii::ExcMessage(
                    "Mapping was considered when writing the restart data, but shall "
                    "not be considered when reading the restart data. This is not supported."));
    }
  }
}

/**
 * Utility function to serialize a `dealii::Triangulation`. This is only implemented for the
 * serial case since we only require the coarsest triangulation to be read from file when
 * deserializing into a `dealii::parallel::distributed::Triangulation`.
 */
template<int dim, typename TriangulationType>
inline void
save_coarse_triangulation(RestartData const & restart_data, TriangulationType const & triangulation)
{
  if constexpr(std::is_same<std::remove_cv_t<TriangulationType>,
                            dealii::parallel::distributed::Triangulation<dim, dim>>::value or
               std::is_same<std::remove_cv_t<TriangulationType>,
                            dealii::parallel::fullydistributed::Triangulation<dim, dim>>::value)
  {
    AssertThrow(false,
                dealii::ExcMessage("Only TriangulationType::Serial, i.e., "
                                   "dealii::Triangulation<dim> supported."));
  }

  MPI_Comm const & mpi_comm = triangulation.get_mpi_communicator();

  // Create folder if not existent.
  create_directories(restart_data.directory_coarse_triangulation, mpi_comm);

  std::string const filename =
    restart_data.directory_coarse_triangulation + restart_data.filename + ".coarse_triangulation";
  if(dealii::Utilities::MPI::this_mpi_process(mpi_comm) == 0)
  {
    // Serialization only creates a single file, move with one process only.
    rename_old_restart_files(filename + ".info", restart_data.n_snapshots_keep);
    rename_old_restart_files(filename + "_triangulation.data", restart_data.n_snapshots_keep);

    // For `dealii::Triangulation` the triangulation is the same for all processes.
    triangulation.save(filename);
  }
}

/**
 * Save the coarse triangulation needed to deserialize a
 * `dealii::parallel::distributed::Triangulation`, see
 * `save_coarse_triangulation()`, reconstructed from the level-0 cells of
 * `triangulation`. The level-0 cells are known on all processes, and are kept
 * in their order, which determines the order of the trees in p4est. Boundary
 * and manifold ids of the faces are not stored, they are not needed to apply
 * the refinements. Nothing is done for other triangulation types, which are
 * deserialized without a coarse triangulation.
 */
template<int dim>
inline void
save_coarse_triangulation_from_level_0(RestartData const &                restart_data,
                                       dealii::Triangulation<dim> const & triangulation)
{
  if(dynamic_cast<dealii::parallel::distributed::Triangulation<dim> const *>(&triangulation) ==
     nullptr)
    return;

  if(dealii::Utilities::MPI::this_mpi_process(triangulation.get_mpi_communicator()) == 0)
  {
    std::vector<dealii::Point<dim>>    vertices;
    std::vector<dealii::CellData<dim>> cells;
    std::vector<unsigned int>          new_vertex_index(triangulation.n_vertices(),
                                               dealii::numbers::invalid_unsigned_int);
    for(auto const & cell : triangulation.cell_iterators_on_level(0))
    {
      dealii::CellData<dim> cell_data(cell->n_vertices());
      for(unsigned int const v : cell->vertex_indices())
      {
        unsigned int const index = cell->vertex_index(v);
        if(new_vertex_index[index] == dealii::numbers::invalid_unsigned_int)
        {
          new_vertex_index[index] = vertices.size();
          vertices.push_back(cell->vertex(v));
        }
        cell_data.vertices[v] = new_vertex_index[index];
      }
      cell_data.material_id = cell->material_id();
      cells.push_back(cell_data);
    }

    dealii::Triangulation<dim> coarse_triangulation;
    coarse_triangulation.create_triangulation(vertices, cells, dealii::SubCellData());
    save_coarse_triangulation<dim>(restart_data, coarse_triangulation);
  }

  MPI_Barrier(triangulation.get_mpi_communicator());
}

// first entry of the file written by `save_amr_cell_ids()`
inline constexpr std::uint64_t amr_cell_ids_magic = 0x4558414447414d52ULL;

inline std::string
generate_amr_cell_ids_filename(RestartData const & restart_data)
{
  return restart_data.directory + restart_data.filename + ".amr_cell_ids";
}

/**
 * Save the `CellId::binary_type` entries of all active cells of `triangulation`
 * so a restarted run with adaptive mesh refinement can reconstruct the exact
 * adapted mesh topology before operator setup. All processes write into the
 * same file, and the order of the entries is arbitrary.
 */
template<int dim>
inline void
save_amr_cell_ids(RestartData const &                restart_data,
                  dealii::Triangulation<dim> const & triangulation)
{
  using BinaryCellId = typename dealii::CellId::binary_type;

  MPI_Comm const mpi_comm = triangulation.get_mpi_communicator();
  create_directories(restart_data.directory, mpi_comm);

  std::vector<BinaryCellId> local_ids;
  for(auto const & cell : triangulation.active_cell_iterators())
  {
    if(cell->is_locally_owned())
      local_ids.push_back(cell->id().template to_binary<dim>());
  }

  std::string const filename = generate_amr_cell_ids_filename(restart_data);
  if(dealii::Utilities::MPI::this_mpi_process(mpi_comm) == 0)
    rename_old_restart_files(filename, restart_data.n_snapshots_keep);
  MPI_Barrier(mpi_comm);

  auto const [offset, count] =
    dealii::Utilities::MPI::partial_and_total_sum(static_cast<std::uint64_t>(local_ids.size()),
                                                  mpi_comm);

  MPI_File file;
  int      ierr = MPI_File_open(
    mpi_comm, filename.c_str(), MPI_MODE_CREATE | MPI_MODE_WRONLY, MPI_INFO_NULL, &file);
  AssertThrow(ierr == MPI_SUCCESS,
              dealii::ExcMessage("Could not open " + filename + " for writing."));
  ierr = MPI_File_set_size(file, 0);
  AssertThrowMPI(ierr);

  std::array<std::uint64_t, 3> const header = {{amr_cell_ids_magic, 1 /* version */, count}};
  if(dealii::Utilities::MPI::this_mpi_process(mpi_comm) == 0)
  {
    ierr = MPI_File_write_at(file, 0, header.data(), sizeof(header), MPI_BYTE, MPI_STATUS_IGNORE);
    AssertThrowMPI(ierr);
  }
  ierr =
    dealii::Utilities::MPI::LargeCount::File_write_at_all_c(file,
                                                            sizeof(header) +
                                                              offset * sizeof(BinaryCellId),
                                                            local_ids.data(),
                                                            local_ids.size() * sizeof(BinaryCellId),
                                                            MPI_BYTE,
                                                            MPI_STATUS_IGNORE);
  AssertThrowMPI(ierr);
  ierr = MPI_File_close(&file);
  AssertThrowMPI(ierr);
}

/**
 * Read an equal share of the entries written by `save_amr_cell_ids()` on each
 * process. Returns false if the file does not exist.
 */
template<int dim>
inline bool
read_amr_cell_ids(std::vector<typename dealii::CellId::binary_type> & cell_ids,
                  std::string const &                                 filename,
                  MPI_Comm const &                                    mpi_comm)
{
  using BinaryCellId = typename dealii::CellId::binary_type;

  std::array<std::uint64_t, 3> header      = {{0, 0, 0}};
  bool                         file_exists = false;
  if(dealii::Utilities::MPI::this_mpi_process(mpi_comm) == 0)
  {
    std::ifstream in(filename, std::ios::binary);
    file_exists = static_cast<bool>(in);
    if(file_exists)
      in.read(reinterpret_cast<char *>(header.data()), sizeof(header));
  }
  file_exists = dealii::Utilities::MPI::broadcast(mpi_comm, file_exists, 0);
  if(not file_exists)
    return false;

  header = dealii::Utilities::MPI::broadcast(mpi_comm, header, 0);
  AssertThrow(header[0] == amr_cell_ids_magic and header[1] == 1,
              dealii::ExcMessage("Invalid header in " + filename));

  std::uint64_t const n_procs = dealii::Utilities::MPI::n_mpi_processes(mpi_comm);
  std::uint64_t const rank    = dealii::Utilities::MPI::this_mpi_process(mpi_comm);
  std::uint64_t const begin   = rank * header[2] / n_procs;
  std::uint64_t const end     = (rank + 1) * header[2] / n_procs;
  cell_ids.resize(end - begin);

  MPI_File file;
  int      ierr = MPI_File_open(mpi_comm, filename.c_str(), MPI_MODE_RDONLY, MPI_INFO_NULL, &file);
  AssertThrowMPI(ierr);
  MPI_Offset file_size = 0;
  ierr                 = MPI_File_get_size(file, &file_size);
  AssertThrowMPI(ierr);
  AssertThrow(static_cast<std::uint64_t>(file_size) ==
                sizeof(header) + header[2] * sizeof(BinaryCellId),
              dealii::ExcMessage("Unexpected size of " + filename));
  ierr =
    dealii::Utilities::MPI::LargeCount::File_read_at_all_c(file,
                                                           sizeof(header) +
                                                             begin * sizeof(BinaryCellId),
                                                           cell_ids.data(),
                                                           cell_ids.size() * sizeof(BinaryCellId),
                                                           MPI_BYTE,
                                                           MPI_STATUS_IGNORE);
  AssertThrowMPI(ierr);
  ierr = MPI_File_close(&file);
  AssertThrowMPI(ierr);

  return true;
}

/**
 * Reconstruct the checkpointed adapted `Grid<dim>` (including coarse multigrid
 * triangulations and registered `GridTransferListener`s such as
 * `MappingDoFVector`) from `<filename>.amr_cell_ids` when restarting an
 * adaptive simulation with `discretization_identical == true`. Returns true if
 * the grid was modified.
 */
template<int dim>
inline bool
restore_adapted_grid_for_restart(Grid<dim> &         grid,
                                 GridData const &    grid_data,
                                 RestartData const & restart_data,
                                 bool const          involves_h_multigrid,
                                 MPI_Comm const &    mpi_comm)
{
  using BinaryCellId = typename dealii::CellId::binary_type;

  if(not restart_data.discretization_identical)
    return false;

  std::string const         filename = generate_amr_cell_ids_filename(restart_data);
  std::vector<BinaryCellId> cell_ids;
  if(not read_amr_cell_ids<dim>(cell_ids, filename, mpi_comm))
    return false;

  // Sort the target cells by coarse cell on processes that are determined by
  // the coarse-cell ID, such that the owners of the current cells can find them.
  unsigned int const n_procs = dealii::Utilities::MPI::n_mpi_processes(mpi_comm);
  std::map<dealii::types::coarse_cell_id, std::vector<BinaryCellId>> target_ids_by_coarse_cell;
  {
    std::map<unsigned int, std::vector<BinaryCellId>> ids_to_send;
    for(auto const & id : cell_ids)
      ids_to_send[dealii::CellId(id).get_coarse_cell_id() % n_procs].push_back(id);
    cell_ids.clear();
    cell_ids.shrink_to_fit();
    for(auto const & rank_and_ids : dealii::Utilities::MPI::some_to_some(mpi_comm, ids_to_send))
      for(auto const & id : rank_and_ids.second)
        target_ids_by_coarse_cell[dealii::CellId(id).get_coarse_cell_id()].push_back(id);
  }

  // Each iteration changes the level of a cell by one at most.
  unsigned int constexpr max_iterations = 64;
  unsigned int iter                     = 0;
  for(; iter < max_iterations; ++iter)
  {
    // Request the target cells for the coarse cells with locally owned
    // descendants.
    std::set<BinaryCellId> target_ids;
    {
      std::set<dealii::types::coarse_cell_id> coarse_cells;
      for(auto const & cell : grid.triangulation->active_cell_iterators())
        if(cell->is_locally_owned())
          coarse_cells.insert(cell->id().get_coarse_cell_id());

      std::map<unsigned int, std::vector<dealii::types::coarse_cell_id>> requests;
      for(auto const & coarse_cell : coarse_cells)
        requests[coarse_cell % n_procs].push_back(coarse_cell);

      std::map<unsigned int, std::vector<BinaryCellId>> answers;
      for(auto const & [rank, requested_cells] :
          dealii::Utilities::MPI::some_to_some(mpi_comm, requests))
      {
        for(auto const & coarse_cell : requested_cells)
        {
          auto const it = target_ids_by_coarse_cell.find(coarse_cell);
          AssertThrow(it != target_ids_by_coarse_cell.end(),
                      dealii::ExcMessage(
                        "Coarse cell mismatch while restoring adapted restart grid."));
          answers[rank].insert(answers[rank].end(), it->second.begin(), it->second.end());
        }
      }
      for(auto const & rank_and_ids : dealii::Utilities::MPI::some_to_some(mpi_comm, answers))
        target_ids.insert(rank_and_ids.second.begin(), rank_and_ids.second.end());
    }

    bool local_flagged = false;
    for(auto const & cell : grid.triangulation->active_cell_iterators())
    {
      if(not cell->is_locally_owned() or target_ids.count(cell->id().template to_binary<dim>()) > 0)
        continue;

      // Coarsen the cell if one of its ancestors is a target cell, otherwise
      // the target cells are descendants.
      bool                                               coarsen  = false;
      typename dealii::Triangulation<dim>::cell_iterator ancestor = cell;
      while(ancestor->level() > 0 and not coarsen)
      {
        ancestor = ancestor->parent();
        coarsen  = target_ids.count(ancestor->id().template to_binary<dim>()) > 0;
      }

      if(coarsen)
        cell->set_coarsen_flag();
      else
        cell->set_refine_flag();
      local_flagged = true;
    }

    if(not dealii::Utilities::MPI::logical_or(local_flagged, mpi_comm))
      break;

    GridUtilities::execute_coarsening_and_refinement(grid,
                                                     grid_data,
                                                     false /* involves_h_multigrid */);
  }

  AssertThrow(iter < max_iterations,
              dealii::ExcMessage("Exceeded maximum iterations restoring adapted restart grid."));

  if(iter > 0 and involves_h_multigrid and grid_data.create_coarse_triangulations)
  {
    GridUtilities::create_coarse_triangulations_after_coarsening_and_refinement(
      grid, grid_data, false /* amr_preserves_boundary_cells */);
  }

  return iter > 0;
}

/**
 * Utility function to store a `std::vector<VectorType>` in a triangulation and serialize.
 * We assume that the `Triangulation(s)` linked to the `DoFHandlers` are all identical.
 * Note also that the sequence of vectors and `DoFHandlers` here and in
 * `deserialize_triangulation_and_load_vectors()` *must* be identical.
 * This function does not consider a mapping to be stored, which has to be
 * provided within the `dof_handlers`, hence treated like all other vectors in serialization), and
 * re-applied after deserialization.
 */
template<int dim, typename VectorType>
inline void
store_vectors_in_triangulation_and_serialize(
  RestartData const &                                       restart_data,
  std::vector<dealii::DoFHandler<dim, dim> const *> const & dof_handlers,
  std::vector<std::vector<VectorType const *>> const &      vectors_per_dof_handler)
{
  AssertThrow(vectors_per_dof_handler.size() > 0,
              dealii::ExcMessage("No vectors to store in triangulation."));
  AssertThrow(vectors_per_dof_handler.size() == dof_handlers.size(),
              dealii::ExcMessage("Number of vectors of vectors and DoFHandlers do not match."));
  auto const & triangulation = dof_handlers.at(0)->get_triangulation();

  // Check if all the `Triangulation(s)` associated with the DoFHandlers point to the same object.
  for(unsigned int i = 1; i < dof_handlers.size(); ++i)
  {
    AssertThrow(&dof_handlers[i]->get_triangulation() == &triangulation,
                dealii::ExcMessage("Triangulations of DoFHandlers are not identical."));
  }

  // Loop over the `DoFHandlers` and store the vectors in the triangulation.
  std::vector<std::shared_ptr<dealii::SolutionTransfer<dim, VectorType>>> solution_transfers;
  std::vector<std::vector<bool>> has_ghost_elements_per_dof_handler;
  for(unsigned int i = 0; i < dof_handlers.size(); ++i)
  {
    // Store ghost state.
    std::vector<bool> has_ghost_elements = get_ghost_state(vectors_per_dof_handler[i]);
    has_ghost_elements_per_dof_handler.push_back(has_ghost_elements);
    for(unsigned int j = 0; j < vectors_per_dof_handler[i].size(); ++j)
    {
      vectors_per_dof_handler[i][j]->update_ghost_values();
      print_vector_l2_norm(*vectors_per_dof_handler[i][j]);
    }

    solution_transfers.push_back(
      std::make_shared<dealii::SolutionTransfer<dim, VectorType>>(*dof_handlers[i]));
    solution_transfers[i]->prepare_for_serialization(vectors_per_dof_handler[i]);
  }

  // Serialize the triangulation keeping a maximum of two snapshots.
  std::string const filename = restart_data.directory + restart_data.filename + ".triangulation";
  MPI_Comm const &  mpi_comm = dof_handlers[0]->get_mpi_communicator();
  if(dealii::Utilities::MPI::this_mpi_process(mpi_comm) == 0)
  {
    // Serialization only creates a single file, move with one process only.
    rename_old_restart_files(filename, restart_data.n_snapshots_keep);
    rename_old_restart_files(filename + ".info", restart_data.n_snapshots_keep);
    rename_old_restart_files(filename + "_fixed.data", restart_data.n_snapshots_keep);
    rename_old_restart_files(filename + "_triangulation.data", restart_data.n_snapshots_keep);
  }

  // Collective call for serialization, general case requires ghosted vectors.
  triangulation.save(filename);

  // Ensure coarse triangulation (for Distributed) and active CellId topology
  // are saved so adaptive simulations restart without extra application hooks.
  {
    std::string const coarse_info = restart_data.directory_coarse_triangulation +
                                    restart_data.filename + ".coarse_triangulation.info";
    bool has_coarse_file = false;
    if(dealii::Utilities::MPI::this_mpi_process(mpi_comm) == 0)
    {
      std::ifstream f(coarse_info.c_str());
      has_coarse_file = static_cast<bool>(f);
    }
    has_coarse_file = dealii::Utilities::MPI::broadcast(mpi_comm, has_coarse_file, 0);
    if(not has_coarse_file)
      save_coarse_triangulation_from_level_0<dim>(restart_data, triangulation);
  }
  save_amr_cell_ids<dim>(restart_data, triangulation);

  // Recover ghost state.
  for(unsigned int i = 0; i < dof_handlers.size(); ++i)
  {
    set_ghost_state(vectors_per_dof_handler[i], has_ghost_elements_per_dof_handler[i]);
  }
}

/**
 * Same as the function above, storing the mapping coordinates as an additional
 * DoF vector.
 */
template<int dim, typename VectorType>
inline void
store_vectors_in_triangulation_and_serialize(
  RestartData const &                                       restart_data,
  std::vector<dealii::DoFHandler<dim, dim> const *> const & dof_handlers,
  std::vector<std::vector<VectorType const *>> const &      vectors_per_dof_handler,
  dealii::Mapping<dim> const &                              mapping,
  dealii::DoFHandler<dim> const *                           dof_handler_mapping,
  unsigned int const                                        mapping_degree)
{
  AssertThrow(vectors_per_dof_handler.size() > 0,
              dealii::ExcMessage("No vectors to store in triangulation."));
  AssertThrow(vectors_per_dof_handler.size() == dof_handlers.size(),
              dealii::ExcMessage("Number of vectors of vectors and DoFHandlers do not match."));

  auto const & triangulation = dof_handlers.at(0)->get_triangulation();

  // Check if all the `Triangulation(s)` associated with the `DoFHandlers` point to the same object.
  for(unsigned int i = 1; i < dof_handlers.size(); ++i)
  {
    AssertThrow(&dof_handlers[i]->get_triangulation() == &triangulation,
                dealii::ExcMessage("Triangulations of DoFHandlers are not identical."));
  }

  // Initialize vector to hold grid coordinates.
  bool       vector_initialized = false;
  VectorType vector_grid_coordinates;
  for(unsigned int i = 0; i < dof_handlers.size(); ++i)
  {
    if(dof_handlers[i] == dof_handler_mapping and not vector_initialized)
    {
      // Cheaper setup if we already have a vector given in the input arguments.
      vector_grid_coordinates.reinit(*vectors_per_dof_handler[i][0],
                                     true /* omit_zeroing_entries */);
      vector_initialized = true;
      break;
    }
  }

  if(not vector_initialized)
  {
    // More expensive setup extracting the `dealii::IndexSet`.
    dealii::IndexSet const & locally_owned_dofs = dof_handler_mapping->locally_owned_dofs();
    dealii::IndexSet const   locally_relevant_dofs =
      dealii::DoFTools::extract_locally_relevant_dofs(*dof_handler_mapping);
    vector_grid_coordinates.reinit(locally_owned_dofs,
                                   locally_relevant_dofs,
                                   dof_handler_mapping->get_mpi_communicator());
  }

  // Fill vector with mapping.
  MappingDoFVector<dim, typename VectorType::value_type> mapping_dof_vector(mapping_degree);
  mapping_dof_vector.fill_grid_coordinates_vector(mapping,
                                                  vector_grid_coordinates,
                                                  *dof_handler_mapping);

  // Attach vector holding mapping and corresponding `dof_handler_mapping`.
  std::vector<std::vector<VectorType const *>> vectors_per_dof_handler_extended =
    vectors_per_dof_handler;
  std::vector<VectorType const *> tmp = {&vector_grid_coordinates};
  vectors_per_dof_handler_extended.push_back(tmp);

  std::vector<dealii::DoFHandler<dim, dim> const *> dof_handlers_extended = dof_handlers;
  dof_handlers_extended.push_back(dof_handler_mapping);

  // Use utility function that ignores the mapping.
  store_vectors_in_triangulation_and_serialize(restart_data,
                                               dof_handlers_extended,
                                               vectors_per_dof_handler_extended);
}

/**
 * Utility function to deserialize the stored triangulation.
 */
template<int dim>
inline std::shared_ptr<dealii::Triangulation<dim>>
deserialize_triangulation(RestartData const &     restart_data,
                          TriangulationType const triangulation_type,
                          MPI_Comm const &        mpi_communicator)
{
  std::shared_ptr<dealii::Triangulation<dim>> triangulation_old;

  std::string const filename = restart_data.directory + restart_data.filename;

  // Deserialize the checkpointed triangulation,
  if(triangulation_type == TriangulationType::Serial)
  {
    triangulation_old = std::make_shared<dealii::Triangulation<dim>>();
    triangulation_old->load(filename + ".triangulation");
  }
  else if(triangulation_type == TriangulationType::Distributed)
  {
    // Deserialize the coarse triangulation to be stored by the user
    // during `create_grid` in the respective application.
    dealii::Triangulation<dim, dim> coarse_triangulation;
    std::string const               filename_coarse_triangulation =
      restart_data.directory_coarse_triangulation + restart_data.filename;
    try
    {
      coarse_triangulation.load(filename_coarse_triangulation + ".coarse_triangulation");
    }
    catch(...)
    {
      AssertThrow(false,
                  dealii::ExcMessage(
                    "Deserializing coarse triangulation expected in\n" +
                    filename_coarse_triangulation +
                    ".coarse_triangulation\n"
                    "make sure to store the coarse grid during `create_grid`\n"
                    "in the respective application.h using TriangulationType::Serial."));
    }

    AssertThrow(coarse_triangulation.all_reference_cells_are_hyper_cube(),
                dealii::ExcMessage("Coarse triangulation contains non-hypercube elements. "
                                   "This is not supported for p::d::Triangulation."));

    std::shared_ptr<dealii::parallel::distributed::Triangulation<dim>> tmp =
      std::make_shared<dealii::parallel::distributed::Triangulation<dim>>(mpi_communicator);

    tmp->copy_triangulation(coarse_triangulation);
    coarse_triangulation.clear();

    // We do not need manifolds when applying the refinements, since we recover the mapping
    // separately.
    tmp->reset_all_manifolds();
    tmp->set_all_manifold_ids(dealii::numbers::flat_manifold_id);
    tmp->load(filename + ".triangulation");

    triangulation_old = std::dynamic_pointer_cast<dealii::Triangulation<dim>>(tmp);
  }
  else if(triangulation_type == TriangulationType::FullyDistributed)
  {
    // Note that the number of MPI processes the triangulation was
    // saved with cannot change and hence autopartitioning is disabled.
    // deal.II checks this in debug mode only, hence read the number of
    // processes from the .info file written by
    // `dealii::parallel::fullydistributed::Triangulation::save()`.
    unsigned int n_mpi_processes_saved = 0;
    if(dealii::Utilities::MPI::this_mpi_process(mpi_communicator) == 0)
    {
      std::ifstream stream(filename + ".triangulation.info");
      AssertThrow(stream, dealii::ExcMessage("Could not read " + filename + ".triangulation.info"));
      std::string header;
      std::getline(stream, header);
      unsigned int version;
      stream >> version >> n_mpi_processes_saved;
    }
    n_mpi_processes_saved =
      dealii::Utilities::MPI::broadcast(mpi_communicator, n_mpi_processes_saved, 0);

    unsigned int const n_mpi_processes = dealii::Utilities::MPI::n_mpi_processes(mpi_communicator);
    AssertThrow(n_mpi_processes_saved == n_mpi_processes,
                dealii::ExcMessage(
                  "The fully distributed triangulation was serialized with " +
                  std::to_string(n_mpi_processes_saved) +
                  " MPI processes, but is deserialized with " + std::to_string(n_mpi_processes) +
                  ". TriangulationType::FullyDistributed requires the same number."));

    std::shared_ptr<dealii::parallel::fullydistributed::Triangulation<dim>> tmp =
      std::make_shared<dealii::parallel::fullydistributed::Triangulation<dim>>(mpi_communicator);
    tmp->load(filename + ".triangulation");

    triangulation_old = std::dynamic_pointer_cast<dealii::Triangulation<dim>>(tmp);
  }
  else
  {
    AssertThrow(false, dealii::ExcMessage("TriangulationType not supported."));
  }

  return triangulation_old;
}

/**
 * Utility function to load vectors via `dealii::SolutionTransfer`
 * assuming the `Triangulation` the `DoFHandler` was initialized with
 * actually stores the related data.
 */
template<int dim, typename VectorType>
inline void
load_vectors(std::vector<std::vector<VectorType *>> &                  vectors_per_dof_handler,
             std::vector<dealii::DoFHandler<dim, dim> const *> const & dof_handlers)
{
  // The `dof_handlers` and `vectors_per_dof_handler` are already initialized and
  // `vectors_per_dof_handler` contain only owned DoFs.
  AssertThrow(vectors_per_dof_handler.size() > 0,
              dealii::ExcMessage("No vectors to load into from triangulation."));
  AssertThrow(vectors_per_dof_handler.size() == dof_handlers.size(),
              dealii::ExcMessage("Number of vectors of vectors and DoFHandlers do not match."));

  // Loop over the DoFHandlers and load the vectors stored in
  // the triangulation the DoFHandlers were initialized with.
  for(unsigned int i = 0; i < dof_handlers.size(); ++i)
  {
    dealii::SolutionTransfer<dim, VectorType> solution_transfer(*dof_handlers[i]);

    // Reinit vectors that do not already have ghost entries.
    bool all_ghosted = false;
    for(unsigned int j = 0; j < vectors_per_dof_handler[i].size(); ++j)
    {
      if(not vectors_per_dof_handler[i][j]->has_ghost_elements())
      {
        all_ghosted = false;
        break;
      }
    }
    if(not all_ghosted)
    {
      dealii::IndexSet const & locally_owned_dofs = dof_handlers[i]->locally_owned_dofs();
      dealii::IndexSet const   locally_relevant_dofs =
        dealii::DoFTools::extract_locally_relevant_dofs(*dof_handlers[i]);
      for(unsigned int j = 0; j < vectors_per_dof_handler[i].size(); ++j)
      {
        if(not vectors_per_dof_handler[i][j]->has_ghost_elements())
        {
          vectors_per_dof_handler[i][j]->reinit(locally_owned_dofs,
                                                locally_relevant_dofs,
                                                dof_handlers[i]->get_mpi_communicator());
        }
      }
    }

    solution_transfer.deserialize(vectors_per_dof_handler[i]);

    for(unsigned int j = 0; j < vectors_per_dof_handler[i].size(); ++j)
    {
      print_vector_l2_norm(*vectors_per_dof_handler[i][j]);
    }
  }
}

/**
 * Same as the above function, but consider for a mapping added as an additional vector
 * added during `store_vectors_in_triangulation_and_serialize()`.
 */
template<int dim, typename VectorType>
inline std::shared_ptr<MappingDoFVector<dim, typename VectorType::value_type>>
load_vectors(std::vector<std::vector<VectorType *>> &                  vectors_per_dof_handler,
             std::vector<dealii::DoFHandler<dim, dim> const *> const & dof_handlers,
             dealii::DoFHandler<dim> const *                           dof_handler_mapping,
             unsigned int const                                        mapping_degree)
{
  // We need a collective call to `SolutionTransfer::deserialize()` with all vectors in a
  // single container. Hence, create a mapping vector and add a pointer to the input argument.
  dealii::IndexSet const & locally_owned_dofs = dof_handler_mapping->locally_owned_dofs();
  VectorType               vector_grid_coordinates(locally_owned_dofs,
                                     dof_handler_mapping->get_mpi_communicator());

  // Standard utility function, sequence as in `store_vectors_in_triangulation_and_serialize()`.
  std::vector<std::vector<VectorType *>> vectors_per_dof_handler_extended = vectors_per_dof_handler;
  std::vector<VectorType *>              tmp = {&vector_grid_coordinates};
  vectors_per_dof_handler_extended.push_back(tmp);
  std::vector<dealii::DoFHandler<dim, dim> const *> dof_handlers_extended = dof_handlers;
  dof_handlers_extended.push_back(dof_handler_mapping);

  load_vectors(vectors_per_dof_handler_extended, dof_handlers_extended);

  // Reconstruct the mapping given the deserialized grid coordinate vector.
  std::shared_ptr<MappingDoFVector<dim, typename VectorType::value_type>> mapping_dof_vector =
    std::make_shared<MappingDoFVector<dim, typename VectorType::value_type>>(mapping_degree);
  mapping_dof_vector->initialize_mapping_from_dof_vector(nullptr /* mapping */,
                                                         vector_grid_coordinates,
                                                         *dof_handler_mapping);
  return mapping_dof_vector;
}

/**
 * Copy DoF vectors from `checkpoint_dof_handler` to `dof_handler` on an
 * identical global mesh and parallel partition by matching locally owned cells
 * via `dealii::CellId`. Even when both triangulations own the same quadrants on
 * each process, their local cell traversal and DoF numbering can differ
 * between a triangulation loaded in one step and one refined incrementally
 * with a multigrid hierarchy.
 */
template<int dim, typename VectorType>
inline void
copy_vectors_by_cell_id(dealii::DoFHandler<dim> const &   checkpoint_dof_handler,
                        std::vector<VectorType *> const & checkpoint_vectors,
                        dealii::DoFHandler<dim> const &   dof_handler,
                        std::vector<VectorType *> const & vectors)
{
  AssertThrow(checkpoint_vectors.size() == vectors.size(),
              dealii::ExcMessage("Number of checkpoint and target vectors must match."));
  if(vectors.empty())
    return;

  AssertThrow(checkpoint_dof_handler.get_fe_collection().size() ==
                dof_handler.get_fe_collection().size(),
              dealii::ExcMessage("Finite elements of checkpoint and target DoFHandlers differ."));
  for(unsigned int i = 0; i < dof_handler.get_fe_collection().size(); ++i)
    AssertThrow(checkpoint_dof_handler.get_fe(i).n_dofs_per_cell() ==
                  dof_handler.get_fe(i).n_dofs_per_cell(),
                dealii::ExcMessage("Finite elements of checkpoint and target DoFHandlers differ."));

  using CellIterator = typename dealii::DoFHandler<dim>::active_cell_iterator;
  using BinaryCellId = typename dealii::CellId::binary_type;
  using Number       = typename VectorType::value_type;

  MPI_Comm const mpi_comm = dof_handler.get_mpi_communicator();

  // sign changes are only needed for vector-valued elements, which are not
  // available for meshes with several types of cells
  auto const & fe      = dof_handler.get_fe(0);
  auto const & ckpt_fe = checkpoint_dof_handler.get_fe(0);

  bool signs_needed = false;
  for(unsigned int b = 0; b < fe.n_base_elements(); ++b)
    if(dynamic_cast<dealii::FE_PolyTensor<dim> const *>(&fe.base_element(b)) != nullptr)
      signs_needed = true;

  std::vector<std::pair<BinaryCellId, CellIterator>> checkpoint_cells;
  for(auto const & cell : checkpoint_dof_handler.active_cell_iterators())
  {
    if(cell->is_locally_owned())
      checkpoint_cells.emplace_back(cell->id().template to_binary<dim>(), cell);
  }
  std::sort(checkpoint_cells.begin(), checkpoint_cells.end(), [](auto const & a, auto const & b) {
    return a.first < b.first;
  });

  std::vector<std::pair<BinaryCellId, CellIterator>> target_cells;
  for(auto const & cell : dof_handler.active_cell_iterators())
  {
    if(cell->is_locally_owned())
      target_cells.emplace_back(cell->id().template to_binary<dim>(), cell);
  }
  std::sort(target_cells.begin(), target_cells.end(), [](auto const & a, auto const & b) {
    return a.first < b.first;
  });

  bool local_partition_identical = (checkpoint_cells.size() == target_cells.size());
  if(local_partition_identical)
  {
    for(std::size_t k = 0; k < target_cells.size(); ++k)
      if(checkpoint_cells[k].first != target_cells[k].first)
      {
        local_partition_identical = false;
        break;
      }
  }

  std::vector<bool> const has_ghost_elements = get_ghost_state(vectors);
  for(auto * vec : vectors)
    vec->zero_out_ghost_values();

  dealii::IndexSet const & locally_owned_dofs = dof_handler.locally_owned_dofs();
  std::vector<dealii::types::global_dof_index> checkpoint_dof_indices;
  std::vector<dealii::types::global_dof_index> dof_indices;
  std::vector<double>                          ckpt_signs(fe.n_dofs_per_cell(), 1.0);
  std::vector<double>                          target_signs(fe.n_dofs_per_cell(), 1.0);

  if(dealii::Utilities::MPI::logical_and(local_partition_identical, mpi_comm))
  {
    VectorType checkpoint_ghosted(checkpoint_dof_handler.locally_owned_dofs(),
                                  dealii::DoFTools::extract_locally_relevant_dofs(
                                    checkpoint_dof_handler),
                                  mpi_comm);

    for(std::size_t v = 0; v < vectors.size(); ++v)
    {
      checkpoint_ghosted.copy_locally_owned_data_from(*checkpoint_vectors[v]);
      checkpoint_ghosted.update_ghost_values();

      for(std::size_t k = 0; k < target_cells.size(); ++k)
      {
        auto const & checkpoint_cell = checkpoint_cells[k].second;
        auto const & target_cell     = target_cells[k].second;

        unsigned int const dpc = target_cell->get_fe().n_dofs_per_cell();
        checkpoint_dof_indices.resize(dpc);
        dof_indices.resize(dpc);
        checkpoint_cell->get_dof_indices(checkpoint_dof_indices);
        target_cell->get_dof_indices(dof_indices);
        if(signs_needed)
        {
          dealii::FETools::get_dof_sign_changes(ckpt_fe,
                                                typename dealii::Triangulation<dim>::cell_iterator(
                                                  checkpoint_cell),
                                                ckpt_signs);
          dealii::FETools::get_dof_sign_changes(
            fe, typename dealii::Triangulation<dim>::cell_iterator(target_cell), target_signs);
        }
        for(unsigned int i = 0; i < dpc; ++i)
        {
          if(locally_owned_dofs.is_element(dof_indices[i]))
          {
            Number val = checkpoint_ghosted(checkpoint_dof_indices[i]);
            if(signs_needed and ckpt_signs[i] * target_signs[i] < 0.0)
              val = -val;
            (*vectors[v])(dof_indices[i]) = val;
          }
        }
      }
    }

    set_ghost_state(vectors, has_ghost_elements);
    return;
  }

  // Distributed CellId routing when checkpoint and target partitions differ.
  unsigned int const n_procs = dealii::Utilities::MPI::n_mpi_processes(mpi_comm);
  unsigned int const n_vecs  = vectors.size();

  auto const dir_rank = [n_procs](BinaryCellId const & bin_id) {
    return static_cast<unsigned int>(dealii::CellId(bin_id).get_coarse_cell_id() % n_procs);
  };

  std::vector<VectorType> ckpt_ghosted(n_vecs);
  dealii::IndexSet const  ckpt_relevant =
    dealii::DoFTools::extract_locally_relevant_dofs(checkpoint_dof_handler);
  for(unsigned int v = 0; v < n_vecs; ++v)
  {
    ckpt_ghosted[v].reinit(checkpoint_dof_handler.locally_owned_dofs(), ckpt_relevant, mpi_comm);
    ckpt_ghosted[v].copy_locally_owned_data_from(*checkpoint_vectors[v]);
    ckpt_ghosted[v].update_ghost_values();
  }

  using CellPacket = std::pair<BinaryCellId, std::vector<double>>;
  std::map<unsigned int, std::vector<CellPacket>> send_ckpt;
  for(auto const & [bin_id, cell] : checkpoint_cells)
  {
    unsigned int const dpc = cell->get_fe().n_dofs_per_cell();
    checkpoint_dof_indices.resize(dpc);
    cell->get_dof_indices(checkpoint_dof_indices);
    if(signs_needed)
    {
      dealii::FETools::get_dof_sign_changes(
        ckpt_fe, typename dealii::Triangulation<dim>::cell_iterator(cell), ckpt_signs);
    }
    std::vector<double> vals(n_vecs * dpc);
    for(unsigned int v = 0; v < n_vecs; ++v)
      for(unsigned int i = 0; i < dpc; ++i)
      {
        double val = static_cast<double>(ckpt_ghosted[v](checkpoint_dof_indices[i]));
        if(signs_needed and ckpt_signs[i] < 0.0)
          val = -val;
        vals[v * dpc + i] = val;
      }
    send_ckpt[dir_rank(bin_id)].emplace_back(bin_id, std::move(vals));
  }
  ckpt_ghosted.clear();

  auto const recv_ckpt = dealii::Utilities::MPI::some_to_some(mpi_comm, send_ckpt);
  send_ckpt.clear();

  std::map<BinaryCellId, std::vector<double>> directory;
  for(auto const & [src_rank, packets] : recv_ckpt)
  {
    (void)src_rank;
    for(auto const & [bin_id, vals] : packets)
      directory[bin_id] = vals;
  }

  std::map<unsigned int, std::vector<std::pair<unsigned int, BinaryCellId>>> send_req;
  for(unsigned int k = 0; k < target_cells.size(); ++k)
    send_req[dir_rank(target_cells[k].first)].emplace_back(k, target_cells[k].first);

  auto const recv_req = dealii::Utilities::MPI::some_to_some(mpi_comm, send_req);
  send_req.clear();

  std::map<unsigned int, std::vector<std::pair<unsigned int, std::vector<double>>>> send_rep;
  for(auto const & [req_rank, reqs] : recv_req)
  {
    auto & rep = send_rep[req_rank];
    rep.reserve(reqs.size());
    for(auto const & [slot, bin_id] : reqs)
    {
      auto const it = directory.find(bin_id);
      AssertThrow(it != directory.end(),
                  dealii::ExcMessage("Target CellId not found in checkpoint directory."));
      rep.emplace_back(slot, it->second);
    }
  }
  directory.clear();

  auto const recv_rep = dealii::Utilities::MPI::some_to_some(mpi_comm, send_rep);
  send_rep.clear();

  dealii::IndexSet const target_relevant =
    dealii::DoFTools::extract_locally_relevant_dofs(dof_handler);
  std::vector<dealii::LinearAlgebra::distributed::Vector<double>> sum_vecs(n_vecs);
  dealii::LinearAlgebra::distributed::Vector<double>              count_vec(locally_owned_dofs,
                                                               target_relevant,
                                                               mpi_comm);
  count_vec = 0.0;
  for(unsigned int v = 0; v < n_vecs; ++v)
  {
    sum_vecs[v].reinit(locally_owned_dofs, target_relevant, mpi_comm);
    sum_vecs[v] = 0.0;
  }

  for(auto const & [src_rank, reps] : recv_rep)
  {
    (void)src_rank;
    for(auto const & [slot, vals] : reps)
    {
      auto const & cell = target_cells[slot].second;

      unsigned int const dpc = cell->get_fe().n_dofs_per_cell();
      AssertDimension(vals.size(), n_vecs * dpc);
      dof_indices.resize(dpc);
      cell->get_dof_indices(dof_indices);
      if(signs_needed)
      {
        dealii::FETools::get_dof_sign_changes(
          fe, typename dealii::Triangulation<dim>::cell_iterator(cell), target_signs);
      }
      for(unsigned int i = 0; i < dpc; ++i)
        count_vec(dof_indices[i]) += 1.0;
      for(unsigned int v = 0; v < n_vecs; ++v)
        for(unsigned int i = 0; i < dpc; ++i)
        {
          double val = vals[v * dpc + i];
          if(signs_needed and target_signs[i] < 0.0)
            val = -val;
          sum_vecs[v](dof_indices[i]) += val;
        }
    }
  }

  count_vec.compress(dealii::VectorOperation::add);
  for(unsigned int v = 0; v < n_vecs; ++v)
  {
    sum_vecs[v].compress(dealii::VectorOperation::add);
    for(unsigned int k = 0; k < locally_owned_dofs.n_elements(); ++k)
    {
      double const cnt = count_vec.local_element(k);
      vectors[v]->local_element(k) =
        (cnt > 0.0) ? static_cast<Number>(sum_vecs[v].local_element(k) / cnt) : Number(0.0);
    }
  }

  set_ghost_state(vectors, has_ghost_elements);
}

} // namespace ExaDG

#endif /* EXADG_TIME_INTEGRATION_RESTART_H_ */
