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

// ExaDG
#include <exadg/structure/material/library/incompressible_neo_hookean.templates.h>
#include <exadg/structure/material/library/instantiate_material.h>

namespace ExaDG
{
namespace Structure
{
EXADG_INSTANTIATE_MATERIAL(IncompressibleNeoHookean, 3, float)
EXADG_INSTANTIATE_MATERIAL(IncompressibleNeoHookean, 3, double)
} // namespace Structure
} // namespace ExaDG
