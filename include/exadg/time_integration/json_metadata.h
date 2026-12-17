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

#ifndef EXADG_TIME_INTEGRATION_JSON_METADATA_H_
#define EXADG_TIME_INTEGRATION_JSON_METADATA_H_

// C/C++
#include <boost/property_tree/json_parser.hpp>
#include <boost/property_tree/ptree.hpp>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

// deal.II
#include <deal.II/base/exceptions.h>
#include <deal.II/base/numbers.h>

// ExaDG
#include <exadg/utilities/enum_utilities.h>

namespace ExaDG
{
/**
 * Human-readable metadata of restart and prestress files, stored as JSON.
 *
 * All values are stored as JSON strings. Floating point numbers are written
 * with `std::numeric_limits<double>::max_digits10` significant digits, such
 * that reading them back gives the identical binary value. Unsigned integers
 * equal to `dealii::numbers::invalid_unsigned_int` are written as "invalid".
 * Enums are written by name. Keys must not contain a dot, since the dot
 * separates the levels of a path in `boost::property_tree`.
 */
class JsonMetadata
{
public:
  JsonMetadata() = default;

  explicit JsonMetadata(std::string const & description)
  {
    put("description", description);
  }

  bool
  has(std::string const & key) const
  {
    return tree.get_child_optional(key).has_value();
  }

  void
  put(std::string const & key, std::string const & value)
  {
    tree.put(key, value);
  }

  void
  put(std::string const & key, char const * value)
  {
    tree.put(key, std::string(value));
  }

  void
  put(std::string const & key, bool const value)
  {
    tree.put(key, value ? std::string("true") : std::string("false"));
  }

  void
  put(std::string const & key, double const value)
  {
    tree.put(key, double_to_string(value));
  }

  template<typename IntegerType,
           typename std::enable_if<std::is_integral<IntegerType>::value and
                                     not std::is_same<IntegerType, bool>::value,
                                   int>::type = 0>
  void
  put(std::string const & key, IntegerType const value)
  {
    if(std::is_same<IntegerType, unsigned int>::value and
       static_cast<unsigned int>(value) == dealii::numbers::invalid_unsigned_int)
      tree.put(key, std::string("invalid"));
    else
      tree.put(key, std::to_string(value));
  }

  template<typename EnumType, typename std::enable_if<std::is_enum<EnumType>::value, int>::type = 0>
  void
  put(std::string const & key, EnumType const value)
  {
    tree.put(key, Utilities::enum_to_string(value));
  }

  void
  put(std::string const & key, std::vector<double> const & values)
  {
    boost::property_tree::ptree array;
    for(double const value : values)
    {
      boost::property_tree::ptree entry;
      entry.put_value(double_to_string(value));
      array.push_back(std::make_pair("", entry));
    }
    tree.put_child(key, array);
  }

  void
  put(std::string const & key, JsonMetadata const & child)
  {
    tree.put_child(key, child.tree);
  }

  std::string
  get_string(std::string const & key) const
  {
    return get_entry(key);
  }

  bool
  get_bool(std::string const & key) const
  {
    std::string const value = get_entry(key);
    AssertThrow(value == "true" or value == "false",
                dealii::ExcMessage("Entry '" + key + "' is not a bool: " + value));
    return value == "true";
  }

  double
  get_double(std::string const & key) const
  {
    return string_to_double(get_entry(key), key);
  }

  template<typename IntegerType>
  IntegerType
  get_integer(std::string const & key) const
  {
    static_assert(std::is_integral<IntegerType>::value, "Integer type required.");

    std::string const value = get_entry(key);
    if(value == "invalid")
    {
      AssertThrow((std::is_same<IntegerType, unsigned int>::value),
                  dealii::ExcMessage("Entry '" + key + "' is invalid."));
      return static_cast<IntegerType>(dealii::numbers::invalid_unsigned_int);
    }

    std::size_t pos    = 0;
    long long   result = 0;
    try
    {
      result = std::stoll(value, &pos);
    }
    catch(...)
    {
      pos = 0;
    }
    AssertThrow(pos == value.size() and pos > 0,
                dealii::ExcMessage("Entry '" + key + "' is not an integer: " + value));
    return static_cast<IntegerType>(result);
  }

  template<typename EnumType>
  EnumType
  get_enum(std::string const & key) const
  {
    EnumType value;
    Utilities::string_to_enum(value, get_entry(key));
    return value;
  }

  std::vector<double>
  get_double_vector(std::string const & key) const
  {
    std::vector<double> values;
    for(auto const & entry : get_child_tree(key))
      values.push_back(string_to_double(entry.second.get_value<std::string>(), key));
    return values;
  }

  JsonMetadata
  get_child(std::string const & key) const
  {
    JsonMetadata child;
    child.tree = get_child_tree(key);
    return child;
  }

  std::string
  to_string() const
  {
    std::ostringstream oss;
    boost::property_tree::write_json(oss, tree, true /* pretty */);
    return oss.str();
  }

  static JsonMetadata
  from_string(std::string const & string)
  {
    JsonMetadata       metadata;
    std::istringstream iss(string);
    boost::property_tree::read_json(iss, metadata.tree);
    return metadata;
  }

  void
  write(std::string const & filename) const
  {
    std::ofstream stream(filename);
    AssertThrow(stream, dealii::ExcMessage("Could not write file " + filename + "."));
    stream << to_string();
    AssertThrow(stream, dealii::ExcMessage("Could not write file " + filename + "."));
  }

  static JsonMetadata
  read(std::string const & filename)
  {
    std::ifstream stream(filename);
    AssertThrow(stream, dealii::ExcMessage("Could not read file " + filename + "."));
    JsonMetadata metadata;
    try
    {
      boost::property_tree::read_json(stream, metadata.tree);
    }
    catch(boost::property_tree::json_parser_error const & error)
    {
      AssertThrow(false,
                  dealii::ExcMessage("File " + filename +
                                     " is not a valid JSON file: " + error.what()));
    }
    return metadata;
  }

  static std::string
  double_to_string(double const value)
  {
    std::ostringstream oss;
    oss << std::scientific << std::setprecision(std::numeric_limits<double>::max_digits10 - 1)
        << value;
    return oss.str();
  }

private:
  std::string
  get_entry(std::string const & key) const
  {
    auto const entry = tree.get_optional<std::string>(key);
    AssertThrow(entry.has_value(), dealii::ExcMessage("Missing entry '" + key + "'."));
    return entry.value();
  }

  boost::property_tree::ptree const &
  get_child_tree(std::string const & key) const
  {
    auto const child = tree.get_child_optional(key);
    AssertThrow(child.has_value(), dealii::ExcMessage("Missing entry '" + key + "'."));
    return child.value();
  }

  static double
  string_to_double(std::string const & value, std::string const & key)
  {
    // `std::strtod()` instead of `std::stod()`, which throws for subnormal
    // numbers.
    char *       end    = nullptr;
    double const result = std::strtod(value.c_str(), &end);
    AssertThrow(not value.empty() and end == value.c_str() + value.size(),
                dealii::ExcMessage("Entry '" + key + "' is not a number: " + value));
    return result;
  }

  boost::property_tree::ptree tree;
};

} // namespace ExaDG

#endif /* EXADG_TIME_INTEGRATION_JSON_METADATA_H_ */
