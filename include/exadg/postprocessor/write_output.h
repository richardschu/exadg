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

#ifndef EXADG_POSTPROCESSOR_WRITE_OUTPUT_H_
#define EXADG_POSTPROCESSOR_WRITE_OUTPUT_H_

// C/C++
#include <fstream>
#include <string>

// deal.II
#include <deal.II/base/bounding_box.h>
#include <deal.II/base/data_out_base.h>
#include <deal.II/base/mpi.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_out.h>
#include <deal.II/grid/grid_tools.h>
#include <deal.II/lac/la_parallel_vector.h>
#include <deal.II/lac/vector.h>
#include <deal.II/numerics/data_out.h>
#include <deal.II/numerics/data_out_faces.h>
#include <deal.II/particles/data_out.h>
#include <deal.II/particles/particle_handler.h>

// ExaDG
#include <exadg/grid/grid_data.h>
#include <exadg/grid/mapping_mixed.h>
#include <exadg/operators/finite_element.h>
#include <exadg/operators/quadrature.h>
#include <exadg/postprocessor/output_data_base.h>
#include <exadg/postprocessor/solution_field.h>
#include <exadg/utilities/create_directories.h>

namespace ExaDG
{
template<int dim>
void
write_surface_mesh(dealii::Triangulation<dim> const & triangulation,
                   dealii::Mapping<dim> const &       mapping,
                   unsigned int const                 n_subdivisions,
                   std::string const &                folder,
                   std::string const &                file,
                   unsigned int const                 counter,
                   MPI_Comm const &                   mpi_comm)
{
  // write surface mesh only
  dealii::DataOutFaces<dim> data_out_surface(true /*surface only*/);
  data_out_surface.attach_triangulation(triangulation);
  data_out_surface.build_patches(mapping, n_subdivisions);
  data_out_surface.write_vtu_with_pvtu_record(folder, file + "_surface", counter, mpi_comm, 4);
}

/**
 * Postprocessor for dealii::DataOutFaces writing the boundary and manifold IDs
 * of the faces, see the documentation of dealii::DataPostprocessor.
 */
template<int dim>
class FaceIDPostprocessor : public dealii::DataPostprocessor<dim>
{
public:
  void
  evaluate_scalar_field(dealii::DataPostprocessorInputs::Scalar<dim> const & inputs,
                        std::vector<dealii::Vector<double>> & computed_quantities) const final
  {
    auto const face = inputs.template get_cell<dim>()->face(inputs.get_face_number());
    for(dealii::Vector<double> & output : computed_quantities)
    {
      output(0) = face->boundary_id();
      output(1) = static_cast<int>(face->manifold_id());
    }
  }

  std::vector<std::string>
  get_names() const final
  {
    return {"boundary_id", "manifold_id"};
  }

  dealii::UpdateFlags
  get_needed_update_flags() const final
  {
    return dealii::update_default;
  }
};

template<int dim>
void
write_boundary_IDs(dealii::Triangulation<dim> const & triangulation,
                   std::string const &                folder,
                   std::string const &                file,
                   MPI_Comm const &                   mpi_communicator)
{
  // In contrast to dealii::GridOut, which writes the boundary faces of the
  // artificial cells as well, dealii::DataOutFaces only writes the boundary
  // faces of the locally owned cells. The postprocessor needs a DoF vector,
  // for which we use a dummy vector (degree 0 is not available for wedges).
  dealii::DoFHandler<dim> dof_handler(triangulation);
  distribute_dofs(dof_handler,
                  *create_finite_element<dim>(get_element_type(triangulation), true, 1, 1));
  dealii::LinearAlgebra::distributed::Vector<double> dummy(dof_handler.locally_owned_dofs(),
                                                           mpi_communicator);

  FaceIDPostprocessor<dim>  postprocessor;
  dealii::DataOutFaces<dim> data_out(true /*surface only*/);
  data_out.attach_dof_handler(dof_handler);
  data_out.add_data_vector(dummy, postprocessor);
  data_out.build_patches(get_linear_mapping(triangulation), 1);
  data_out.write_vtu_with_pvtu_record(folder, file + "_boundary_IDs", 0, mpi_communicator, 4);
}

/**
 * Largest number of subdivisions of a cell supported by dealii::DataOut for all
 * cells of the triangulation. Two subdivisions of a simplex are written as one
 * quadratic cell, while wedges and pyramids can not be subdivided.
 */
template<int dim>
unsigned int
get_max_n_subdivisions(dealii::Triangulation<dim> const & triangulation)
{
  if(triangulation.all_reference_cells_are_hyper_cube())
    return dealii::numbers::invalid_unsigned_int;
  else if(dim == 2 or triangulation.all_reference_cells_are_simplex())
    return 2;
  else
    return 1;
}

template<int dim>
void
write_grid(dealii::Triangulation<dim> const & triangulation,
           dealii::Mapping<dim> const &       mapping,
           unsigned int const                 n_subdivisions,
           std::string const &                folder,
           std::string const &                file,
           unsigned int const &               counter,
           MPI_Comm const &                   mpi_comm,
           bool const                         write_subdomain = true)
{
  std::string filename = file + "_grid";

  dealii::DataOut<dim> data_out;

  // Higher-order cells are only supported for hypercubes.
  bool const all_hyper_cube = triangulation.all_reference_cells_are_hyper_cube();

  dealii::DataOutBase::VtkFlags flags;
  flags.write_higher_order_cells = n_subdivisions > 1 and all_hyper_cube;
  data_out.set_flags(flags);

  data_out.attach_triangulation(triangulation);

  // MPI rank owning the cell (the data of the other cells are not written).
  dealii::Vector<float> subdomain;
  if(write_subdomain)
  {
    subdomain.reinit(triangulation.n_active_cells());
    subdomain = static_cast<float>(dealii::Utilities::MPI::this_mpi_process(mpi_comm));
    data_out.add_data_vector(subdomain, "subdomain", dealii::DataOut<dim>::type_cell_data);
  }

  data_out.build_patches(mapping,
                         std::min(n_subdivisions, get_max_n_subdivisions(triangulation)),
                         dealii::DataOut<dim>::curved_inner_cells);

  create_directories(folder, mpi_comm);
  data_out.write_vtu_with_pvtu_record(folder, filename, counter, mpi_comm, 4);
}

template<int dim>
void
write_points(dealii::Triangulation<dim> const &      triangulation,
             dealii::Mapping<dim> const &            mapping,
             std::vector<dealii::Point<dim>> const & points,
             std::string const &                     folder,
             std::string const &                     file,
             unsigned int const                      counter,
             MPI_Comm const &                        mpi_comm)
{
  std::string filename = file + "_points";

  dealii::Particles::ParticleHandler<dim, dim> particle_handler(triangulation, mapping);

  particle_handler.insert_particles(points);

  dealii::Particles::DataOut<dim, dim> particle_output;
  particle_output.build_patches(particle_handler);
  particle_output.write_vtu_with_pvtu_record(folder, filename, counter, mpi_comm);
}

template<int dim>
void
write_points_in_dummy_triangulation(std::vector<dealii::Point<dim>> const & points,
                                    std::string const &                     folder,
                                    std::string const &                     file,
                                    unsigned int const                      counter,
                                    MPI_Comm const &                        mpi_comm)
{
  dealii::BoundingBox<dim> bounding_box(points);
  auto const               boundary_points =
    bounding_box.create_extended(1e-3 * std::pow(bounding_box.volume(), 1.0 / ((double)dim)))
      .get_boundary_points();

  dealii::Triangulation<dim> particle_dummy_tria;
  dealii::GridGenerator::hyper_rectangle(particle_dummy_tria,
                                         boundary_points.first,
                                         boundary_points.second);

  dealii::MappingQGeneric<dim> particle_dummy_mapping(1 /* mapping_degree */);

  write_points(
    particle_dummy_tria, particle_dummy_mapping, points, folder, file, counter, mpi_comm);
}

// Reads the `(time, filename)` entries of an existing `.pvd` record written by
// `update_pvd_record()` whose files `<file>_<counter>.pvtu` or
// `<file>_<counter>.vtu` have a counter smaller than `output_counter`. Returns no entries if there
// is no such file.
inline std::vector<std::pair<double, std::string>>
read_pvd_record(std::string const & pvd_filename,
                std::string const & file,
                unsigned int const  output_counter)
{
  std::vector<std::pair<double, std::string>> times_and_names;

  std::ifstream input(pvd_filename);
  std::string   line;
  while(std::getline(input, line))
  {
    std::string const time_key = "timestep=\"";
    std::string const file_key = "file=\"";

    std::size_t const time_begin = line.find(time_key);
    std::size_t const file_begin = line.find(file_key);
    if(time_begin == std::string::npos or file_begin == std::string::npos)
    {
      continue;
    }

    std::size_t const time_value = time_begin + time_key.size();
    std::size_t const file_value = file_begin + file_key.size();
    std::string const time_string =
      line.substr(time_value, line.find('"', time_value) - time_value);
    std::string const vtu_filename =
      line.substr(file_value, line.find('"', file_value) - file_value);

    // Extract the counter from `<file>_<counter>.pvtu` or `<file>_<counter>.vtu`.
    std::string const prefix = file + "_";
    std::string const suffix =
      vtu_filename.substr(std::min(vtu_filename.rfind('.'), vtu_filename.size()));
    if((suffix != ".pvtu" and suffix != ".vtu") or
       vtu_filename.size() <= prefix.size() + suffix.size() or
       vtu_filename.compare(0, prefix.size(), prefix) != 0)
    {
      continue;
    }
    std::string const counter_string =
      vtu_filename.substr(prefix.size(), vtu_filename.size() - prefix.size() - suffix.size());
    if(counter_string.find_first_not_of("0123456789") != std::string::npos)
    {
      continue;
    }

    if(std::stoul(counter_string) < output_counter)
    {
      times_and_names.emplace_back(std::stod(time_string), vtu_filename);
    }
  }

  return times_and_names;
}

// Appends `(time, filename)` to `times_and_names` and (re-)writes a `.pvd` record file on rank 0
// used by ParaView to associate a vtu file with simulation time.
inline void
update_pvd_record(std::vector<std::pair<double, std::string>> & times_and_names,
                  double const                                  time,
                  std::string const &                           filename,
                  std::string const &                           directory,
                  std::string const &                           file,
                  unsigned int const                            output_counter,
                  MPI_Comm const &                              mpi_comm)
{
  if(dealii::Utilities::MPI::this_mpi_process(mpi_comm) == 0)
  {
    // The first output of a fresh simulation has counter 0. After a restart,
    // the time control continues counting from the restart time, so the
    // entries for the files already written before are kept. Files from the
    // current counter on are (re-)written, so their entries are dropped.
    std::string const pvd_filename = directory + file + ".pvd";
    if(times_and_names.empty() and output_counter > 0)
    {
      times_and_names = read_pvd_record(pvd_filename, file, output_counter);
    }

    times_and_names.emplace_back(time, filename);
    std::ofstream pvd_output(pvd_filename);
    dealii::DataOutBase::write_pvd_record(pvd_output, times_and_names);
  }
}

template<int dim, typename Number>
class VectorWriter
{
public:
  VectorWriter(OutputDataBase const & output_data,
               unsigned int const &   output_counter,
               MPI_Comm const &       mpi_comm)
    : output_data(output_data),
      output_counter(output_counter),
      mpi_comm(mpi_comm),
      n_subdivisions(output_data.degree)
  {
    // Write higher order output.
    dealii::DataOutBase::VtkFlags flags;
    flags.write_higher_order_cells = output_data.write_higher_order;
    data_out.set_flags(flags);
  }

  // Note that the vectors must remain valid until we call `write_pvtu()`, which is not the
  // responsibility of this class.
  template<typename VectorType>
  void
  add_data_vector(VectorType const &               vector,
                  dealii::DoFHandler<dim> const &  dof_handler,
                  std::vector<std::string> const & component_names,
                  std::vector<bool> const &        component_is_part_of_vector = {false})
  {
    if(get_element_type(dof_handler.get_triangulation()) == ElementType::Mixed)
    {
      n_subdivisions =
        std::min(n_subdivisions, get_max_n_subdivisions(dof_handler.get_triangulation()));

      AssertThrow(not(output_data.write_higher_order),
                  dealii::ExcMessage("Higher-order output is not available for mixed meshes."));
    }

    unsigned int n_components = component_names.size();
    AssertThrow(n_components > 0, dealii::ExcMessage("Provide names for each component."));

    AssertThrow(n_components == component_is_part_of_vector.size(),
                dealii::ExcMessage("Provide names and vector info for each component."));

    // Vector entries are to be interpreted as components of a vector.
    if(n_components > 1)
    {
      std::vector<dealii::DataComponentInterpretation::DataComponentInterpretation>
        data_component_interpretation(n_components,
                                      dealii::DataComponentInterpretation::component_is_scalar);
      for(unsigned int i = 0; i < n_components; ++i)
      {
        if(component_is_part_of_vector[i])
        {
          data_component_interpretation[i] =
            dealii::DataComponentInterpretation::component_is_part_of_vector;
        }
      }
      data_out.add_data_vector(dof_handler, vector, component_names, data_component_interpretation);
    }
    else
    {
      data_out.add_data_vector(dof_handler, vector, component_names[0]);
    }
  }

  void
  add_fields(
    std::vector<dealii::ObserverPointer<SolutionField<dim, Number>>> const & additional_fields)
  {
    for(auto & additional_field : additional_fields)
    {
      if(additional_field->get_type() == SolutionFieldType::scalar)
      {
        data_out.add_data_vector(additional_field->get_dof_handler(),
                                 additional_field->get(),
                                 additional_field->get_name());
      }
      else if(additional_field->get_type() == SolutionFieldType::cellwise)
      {
        data_out.add_data_vector(additional_field->get(), additional_field->get_name());
      }
      else if(additional_field->get_type() == SolutionFieldType::vector)
      {
        std::vector<std::string> names(dim, additional_field->get_name());
        std::vector<dealii::DataComponentInterpretation::DataComponentInterpretation>
          component_interpretation(
            dim, dealii::DataComponentInterpretation::component_is_part_of_vector);

        data_out.add_data_vector(additional_field->get_dof_handler(),
                                 additional_field->get(),
                                 names,
                                 component_interpretation);
      }
      else
      {
        AssertThrow(false, dealii::ExcMessage("This `SolutionFieldType` is not implemented."));
      }
    }
  }

  void
  write_aspect_ratio(dealii::DoFHandler<dim> const & dof_handler,
                     dealii::Mapping<dim> const &    mapping)
  {
    // Add aspect ratio. Vector needs to survive until build_patches.
    if(output_data.write_aspect_ratio)
    {
      dealii::Triangulation<dim> const & tria = dof_handler.get_triangulation();

      ElementType const element_type = get_element_type(tria);

      AssertThrow(element_type != ElementType::Mixed,
                  dealii::ExcMessage("The aspect ratio is not available for mixed meshes."));

      std::shared_ptr<dealii::hp::QCollection<dim>> quadrature =
        create_quadrature<dim>(element_type, 4);

      aspect_ratios =
        dealii::GridTools::compute_aspect_ratio_of_cells(mapping, tria, (*quadrature)[0]);
      data_out.add_data_vector(aspect_ratios, "aspect_ratio");
    }
  }

  // Write pvtu output and return the (directory-less) name of the pvtu record so that callers can
  // accumulate it into a `.pvd` file via `update_pvd_record()`.
  std::string
  write_pvtu(dealii::Mapping<dim> const * mapping = nullptr)
  {
    // Build patches, vectors to export must stay in scope until after this call.
    if(mapping == nullptr)
    {
      data_out.build_patches(n_subdivisions);
    }
    else
    {
      data_out.build_patches(*mapping, n_subdivisions, dealii::DataOut<dim>::curved_inner_cells);
    }

    unsigned int constexpr n_groups = 4;
    return data_out.write_vtu_with_pvtu_record(
      output_data.directory, output_data.filename, output_counter, mpi_comm, n_groups);
  }

private:
  OutputDataBase const                                output_data;
  unsigned int                                        output_counter;
  dealii::ObserverPointer<dealii::Mapping<dim> const> mapping;
  MPI_Comm const                                      mpi_comm;

  unsigned int n_subdivisions;

  dealii::Vector<double> aspect_ratios;

  dealii::DataOut<dim> data_out;
};

} // namespace ExaDG

#endif /* EXADG_POSTPROCESSOR_WRITE_OUTPUT_H_ */
