cmake_minimum_required(VERSION 3.5.0)
find_package(ros_industrial_cmake_boilerplate REQUIRED)

extract_package_metadata(pkg)
project(${pkg_extracted_name} VERSION ${pkg_extracted_version} LANGUAGES CXX)

set(TRAJOPT_PIQP_VERSION "0.8.0")

set(TRAJOPT_PIQP_BLASFEO_ROOT ""
    CACHE PATH "Prefix of a BLASFEO install to build PIQP with BUILD_WITH_BLASFEO=ON (empty: PIQP without BLASFEO)")

set(PIQP_BLASFEO_CACHE_ARGS)
if(TRAJOPT_PIQP_BLASFEO_ROOT)
  set(PIQP_BLASFEO_INCLUDE_DIR "${TRAJOPT_PIQP_BLASFEO_ROOT}/include")
  set(PIQP_BLASFEO_CONFIG_DIR "${TRAJOPT_PIQP_BLASFEO_ROOT}/share/cmake/blasfeo")
  set(PIQP_BLASFEO_REQUIRED_FILES "${PIQP_BLASFEO_INCLUDE_DIR}/blasfeo_target.h"
                                  "${PIQP_BLASFEO_CONFIG_DIR}/blasfeoConfig.cmake")
  if(WIN32)
    set(PIQP_BLASFEO_LIBRARY "${TRAJOPT_PIQP_BLASFEO_ROOT}/lib/blasfeo.lib")
    list(APPEND PIQP_BLASFEO_REQUIRED_FILES "${TRAJOPT_PIQP_BLASFEO_ROOT}/bin/blasfeo.dll")
  else()
    set(PIQP_BLASFEO_LIBRARY
        "${TRAJOPT_PIQP_BLASFEO_ROOT}/lib/${CMAKE_SHARED_LIBRARY_PREFIX}blasfeo${CMAKE_SHARED_LIBRARY_SUFFIX}")
  endif()
  list(APPEND PIQP_BLASFEO_REQUIRED_FILES "${PIQP_BLASFEO_LIBRARY}")
  foreach(required_file ${PIQP_BLASFEO_REQUIRED_FILES})
    if(NOT EXISTS "${required_file}")
      message(FATAL_ERROR "TRAJOPT_PIQP_BLASFEO_ROOT is set to ${TRAJOPT_PIQP_BLASFEO_ROOT}, but ${required_file} "
                          "does not exist")
    endif()
  endforeach()

  # A PIQP built with BLASFEO resolves its blasfeo dependency in config mode through blasfeo_DIR
  set(blasfeo_DIR "${PIQP_BLASFEO_CONFIG_DIR}")
  # PIQP's Findblasfeo.cmake searches default paths unless the include dir and library are given
  set(PIQP_BLASFEO_CACHE_ARGS
      -DBUILD_WITH_BLASFEO:BOOL=ON
      -Dblasfeo_DIR:PATH=${PIQP_BLASFEO_CONFIG_DIR}
      -Dblasfeo_INCLUDE_DIR:PATH=${PIQP_BLASFEO_INCLUDE_DIR}
      -Dblasfeo_LIBRARY:FILEPATH=${PIQP_BLASFEO_LIBRARY})
endif()

# PIQP's package version file only accepts an exact match, so do not request a version and check the minimum here
find_package(piqp QUIET)
if(piqp_FOUND AND piqp_VERSION VERSION_LESS 0.8.0)
  message(WARNING "Ignoring PIQP ${piqp_VERSION} found at ${piqp_DIR}: trajopt requires PIQP 0.8.0 or newer")
  set(piqp_FOUND FALSE)
endif()

if(piqp_FOUND AND TRAJOPT_PIQP_BLASFEO_ROOT)
  get_target_property(PIQP_INTERFACE_DEFINITIONS piqp::piqp INTERFACE_COMPILE_DEFINITIONS)
  if(NOT
     "PIQP_HAS_BLASFEO"
     IN_LIST
     PIQP_INTERFACE_DEFINITIONS)
    message(FATAL_ERROR "TRAJOPT_PIQP_BLASFEO_ROOT is set, but PIQP ${piqp_VERSION} found at ${piqp_DIR} was not "
                        "built with BLASFEO. Rebuild it with BUILD_WITH_BLASFEO=ON or remove it from the search path.")
  endif()
endif()

if(NOT piqp_FOUND AND NOT TRAJOPT_PIQP_DISABLED)
  message(WARNING "No valid PIQP version found. Cloning PIQP ${TRAJOPT_PIQP_VERSION} into build directory")
  if(TRAJOPT_PIQP_BLASFEO_ROOT)
    message(STATUS "Building PIQP with BLASFEO from ${TRAJOPT_PIQP_BLASFEO_ROOT}")
  endif()

  include(ExternalProject)

  ExternalProject_Add(
    piqp
    GIT_REPOSITORY https://github.com/PREDICT-EPFL/piqp
    GIT_TAG v${TRAJOPT_PIQP_VERSION}
    GIT_SHALLOW TRUE
    SOURCE_DIR ${CMAKE_BINARY_DIR}-src
    BINARY_DIR ${CMAKE_BINARY_DIR}-build
    CMAKE_CACHE_ARGS
      -DCMAKE_INSTALL_PREFIX:STRING=${CMAKE_INSTALL_PREFIX}
      -DCMAKE_BUILD_TYPE:STRING=Release
      -DCMAKE_TOOLCHAIN_FILE:STRING=${CMAKE_TOOLCHAIN_FILE}
      -DVCPKG_TARGET_TRIPLET:STRING=${VCPKG_TARGET_TRIPLET}
      -DBUILD_SHARED_LIBS:BOOL=ON
      # PIQP's tests and examples need Matio and fetch googletest
      -DBUILD_TESTS:BOOL=OFF
      -DBUILD_EXAMPLES:BOOL=OFF
      # trajopt links only the C++ library
      -DBUILD_C_INTERFACE:BOOL=OFF
      ${PIQP_BLASFEO_CACHE_ARGS})

  if(TRAJOPT_PACKAGE)
    set(CPACK_BUILD_SOURCE_DIRS "${CMAKE_BINARY_DIR}-src;${CMAKE_BINARY_DIR}-build")
    set(CPACK_INSTALL_CMAKE_PROJECTS "${CMAKE_BINARY_DIR}-build;${PROJECT_NAME};ALL;/")
    cpack(
      VERSION ${pkg_extracted_version} MAINTAINER <https://github.com/tesseract-robotics/trajopt>
      VENDOR "ROS-Industrial"
      DESCRIPTION ${pkg_extracted_description}
      PACKAGE_PREFIX ${TRAJOPT_PACKAGE_PREFIX}
      LINUX_DEPENDS "libeigen3-dev"
      WINDOWS_DEPENDS "Eigen3")
  endif()
endif()

if(TRAJOPT_ENABLE_TESTING AND TRAJOPT_PIQP_BLASFEO_ROOT AND NOT TRAJOPT_PIQP_DISABLED)
  enable_testing()
  add_subdirectory(test)
endif()

install(FILES package.xml DESTINATION share/${PROJECT_NAME})
