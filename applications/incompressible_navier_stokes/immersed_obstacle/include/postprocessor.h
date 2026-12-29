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

#ifndef APPLICATIONS_INCOMPRESSIBLE_NAVIER_STOKES_IMMERSED_OBSTACLE_INCLUDE_POSTPROCESSOR_H_
#define APPLICATIONS_INCOMPRESSIBLE_NAVIER_STOKES_IMMERSED_OBSTACLE_INCLUDE_POSTPROCESSOR_H_

// C/C++
#include <fstream>

// deal.II
#include <deal.II/fe/fe_values.h>

// ExaDG
#include <exadg/incompressible_navier_stokes/postprocessor/postprocessor.h>
#include <exadg/utilities/create_directories.h>

// application
#include "grid.h"

namespace ExaDG
{
namespace IncNS
{
namespace ImmersedObstacleApplication
{
template<int dim>
struct MyPostProcessorData
{
  PostProcessorData<dim> pp_data;
  ChannelGeometry        geometry;
  std::string            directory;
  std::string            name;
  double                 end_time;
  bool                   write_solution;
  bool                   print_pressure_drop;
};

/*
 * Writes the history of integral quantities into <directory>/<name>.csv and the solution in the
 * quadrature points of all cells into <directory>/<name>.rank<r>.bin (JxW, x, u, p) at the end of
 * the simulation. The latter allows to compare solutions on meshes that have cells in common.
 */
template<int dim, typename Number>
class MyPostProcessor : public PostProcessor<dim, Number>
{
public:
  typedef PostProcessor<dim, Number> Base;
  typedef typename Base::VectorType  VectorType;
  typedef typename Base::Operator    Operator;

  MyPostProcessor(MyPostProcessorData<dim> const & data, MPI_Comm const & mpi_comm)
    : Base(data.pp_data, mpi_comm), data(data)
  {
  }

  void
  setup(Operator const & pde_operator_in, bool const restarted_simulation) final
  {
    Base::setup(pde_operator_in, restarted_simulation);
    pde_operator = &pde_operator_in;
    append       = restarted_simulation;
    create_directories(data.directory, this->mpi_comm);
  }

  void
  do_postprocessing(VectorType const &     velocity,
                    VectorType const &     pressure,
                    double const           time,
                    types::time_step const time_step_number) final
  {
    Base::do_postprocessing(velocity, pressure, time, time_step_number);

    bool const unsteady = Utilities::is_unsteady_timestep(time_step_number);

    velocity.update_ghost_values();
    pressure.update_ghost_values();

    write_integral_quantities(velocity, pressure, time);

    if(data.write_solution and (not unsteady or time > data.end_time * (1.0 - 1.e-10)))
      write_solution(velocity, pressure);

    velocity.zero_out_ghost_values();
    pressure.zero_out_ghost_values();
  }

private:
  void
  write_integral_quantities(VectorType const & velocity,
                            VectorType const & pressure,
                            double const       time)
  {
    auto const & dof_u   = pde_operator->get_dof_handler_u();
    auto const & dof_p   = pde_operator->get_dof_handler_p();
    auto const & mapping = *pde_operator->get_mapping();

    dealii::FEValuesExtractors::Vector const vector(0);

    // 0: area inlet, 1: inflow, 2: pressure inlet, 3: area outlet, 4: outflow, 5: pressure outlet,
    // 6...: velocity in the block, last: volume of the block
    std::vector<double> sum(6 + dim + 1, 0.0);
    double              max_velocity_block = 0.0;

    unsigned int const degree = dof_u.get_fe_collection().max_degree();

    for(auto const & cell_u : dof_u.active_cell_iterators())
    {
      if(not cell_u->is_locally_owned())
        continue;

      auto const cell_p = cell_u->as_dof_handler_iterator(dof_p);
      auto const type   = cell_u->reference_cell();

      if(data.geometry.is_in_block(cell_u->center()))
      {
        auto const                          quadrature = type.get_gauss_type_quadrature(degree + 1);
        dealii::FEValues<dim>               fe_u(mapping,
                                   cell_u->get_fe(),
                                   quadrature,
                                   dealii::update_values | dealii::update_JxW_values);
        std::vector<dealii::Tensor<1, dim>> u(quadrature.size());
        fe_u.reinit(cell_u);
        fe_u[vector].get_function_values(velocity, u);
        for(unsigned int q = 0; q < quadrature.size(); ++q)
        {
          for(unsigned int d = 0; d < dim; ++d)
            sum[6 + d] += u[q][d] * fe_u.JxW(q);
          sum[6 + dim] += fe_u.JxW(q);
          max_velocity_block = std::max(max_velocity_block, u[q].norm());
        }
      }

      for(unsigned int const f : cell_u->face_indices())
      {
        if(not cell_u->face(f)->at_boundary() or cell_u->face(f)->boundary_id() > 1)
          continue;

        unsigned int const offset = 3 * cell_u->face(f)->boundary_id();
        auto const quadrature = type.face_reference_cell(f).get_gauss_type_quadrature(degree + 1);
        dealii::FEFaceValues<dim>           fe_u(mapping,
                                       cell_u->get_fe(),
                                       quadrature,
                                       dealii::update_values | dealii::update_JxW_values |
                                         dealii::update_normal_vectors);
        dealii::FEFaceValues<dim>           fe_p(mapping,
                                       cell_p->get_fe(),
                                       quadrature,
                                       dealii::update_values);
        std::vector<dealii::Tensor<1, dim>> u(quadrature.size());
        std::vector<Number>                 p(quadrature.size());
        fe_u.reinit(cell_u, f);
        fe_p.reinit(cell_p, f);
        fe_u[vector].get_function_values(velocity, u);
        fe_p.get_function_values(pressure, p);
        for(unsigned int q = 0; q < quadrature.size(); ++q)
        {
          sum[offset + 0] += fe_u.JxW(q);
          sum[offset + 1] += u[q] * fe_u.normal_vector(q) * fe_u.JxW(q);
          sum[offset + 2] += p[q] * fe_u.JxW(q);
        }
      }
    }

    dealii::Utilities::MPI::sum(sum, this->mpi_comm, sum);
    max_velocity_block = dealii::Utilities::MPI::max(max_velocity_block, this->mpi_comm);

    dealii::Tensor<1, dim> const force =
      pde_operator->calculate_force_on_immersed_obstacle(velocity);

    double const pressure_drop = sum[2] / sum[0] - sum[5] / sum[3];

    if(dealii::Utilities::MPI::this_mpi_process(this->mpi_comm) == 0)
    {
      if(data.print_pressure_drop)
        std::cout << "Time " << std::scientific << std::setprecision(4) << time
                  << ", pressure drop " << pressure_drop << std::endl;

      std::ofstream file(data.directory + data.name + ".csv",
                         append ? std::ios::app : std::ios::trunc);
      if(not append)
      {
        file << "time,flow_rate_in,flow_rate_out,pressure_drop,max_velocity_block";
        for(unsigned int d = 0; d < dim; ++d)
          file << ",mean_velocity_block_" << d;
        for(unsigned int d = 0; d < dim; ++d)
          file << ",force_obstacle_" << d;
        file << std::endl;
      }
      append = true;

      double const volume_block = std::max(sum[6 + dim], 1.e-300);
      file << std::scientific << std::setprecision(12) << time << "," << -sum[1] << "," << sum[4]
           << "," << pressure_drop << "," << max_velocity_block;
      for(unsigned int d = 0; d < dim; ++d)
        file << "," << sum[6 + d] / volume_block;
      for(unsigned int d = 0; d < dim; ++d)
        file << "," << force[d];
      file << std::endl;
    }
  }

  void
  write_solution(VectorType const & velocity, VectorType const & pressure) const
  {
    auto const & dof_u   = pde_operator->get_dof_handler_u();
    auto const & dof_p   = pde_operator->get_dof_handler_p();
    auto const & mapping = *pde_operator->get_mapping();

    dealii::FEValuesExtractors::Vector const vector(0);

    std::ofstream file(data.directory + data.name + ".rank" +
                         std::to_string(dealii::Utilities::MPI::this_mpi_process(this->mpi_comm)) +
                         ".bin",
                       std::ios::binary);

    unsigned int const degree = dof_u.get_fe_collection().max_degree();

    for(auto const & cell_u : dof_u.active_cell_iterators())
    {
      if(not cell_u->is_locally_owned())
        continue;

      auto const cell_p     = cell_u->as_dof_handler_iterator(dof_p);
      auto const quadrature = cell_u->reference_cell().get_gauss_type_quadrature(degree + 1);

      dealii::FEValues<dim> fe_u(mapping,
                                 cell_u->get_fe(),
                                 quadrature,
                                 dealii::update_values | dealii::update_JxW_values |
                                   dealii::update_quadrature_points);
      dealii::FEValues<dim> fe_p(mapping, cell_p->get_fe(), quadrature, dealii::update_values);
      std::vector<dealii::Tensor<1, dim>> u(quadrature.size());
      std::vector<Number>                 p(quadrature.size());
      fe_u.reinit(cell_u);
      fe_p.reinit(cell_p);
      fe_u[vector].get_function_values(velocity, u);
      fe_p.get_function_values(pressure, p);

      for(unsigned int q = 0; q < quadrature.size(); ++q)
      {
        std::array<double, 2 * dim + 2> values;
        values[0] = fe_u.JxW(q);
        for(unsigned int d = 0; d < dim; ++d)
        {
          values[1 + d]       = fe_u.quadrature_point(q)[d];
          values[1 + dim + d] = u[q][d];
        }
        values[1 + 2 * dim] = p[q];
        file.write(reinterpret_cast<char const *>(values.data()), sizeof(values));
      }
    }
  }

  MyPostProcessorData<dim> const data;

  dealii::ObserverPointer<Operator const> pde_operator;

  bool append = false;
};

} // namespace ImmersedObstacleApplication
} // namespace IncNS
} // namespace ExaDG

#endif /* APPLICATIONS_INCOMPRESSIBLE_NAVIER_STOKES_IMMERSED_OBSTACLE_INCLUDE_POSTPROCESSOR_H_ */
