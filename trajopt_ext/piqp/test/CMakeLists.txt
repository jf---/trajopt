# Builds a downstream project against the PIQP this package provides and solves a QP with the BLASFEO-only
# sparse_multistage KKT solver. Runs after the build, once PIQP is installed to CMAKE_INSTALL_PREFIX.
if(piqp_FOUND)
  set(PIQP_CONSUMER_FIND_ARGS "-Dpiqp_DIR=${piqp_DIR}")
else()
  set(PIQP_CONSUMER_PREFIX_PATH ${CMAKE_INSTALL_PREFIX} ${CMAKE_PREFIX_PATH})
  string(
    REPLACE ";"
            "$<SEMICOLON>"
            PIQP_CONSUMER_PREFIX_PATH
            "${PIQP_CONSUMER_PREFIX_PATH}")
  set(PIQP_CONSUMER_FIND_ARGS "-DCMAKE_PREFIX_PATH=${PIQP_CONSUMER_PREFIX_PATH}")
endif()

add_test(
  NAME piqp_blasfeo_consumer
  COMMAND
    ${CMAKE_CTEST_COMMAND} --build-and-test ${CMAKE_CURRENT_SOURCE_DIR}/blasfeo_consumer
    ${CMAKE_CURRENT_BINARY_DIR}/blasfeo_consumer --build-generator ${CMAKE_GENERATOR} --build-makeprogram
    ${CMAKE_MAKE_PROGRAM} --build-config $<CONFIG> --build-options -DCMAKE_BUILD_TYPE=$<CONFIG>
    -DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER} -DCMAKE_TOOLCHAIN_FILE=${CMAKE_TOOLCHAIN_FILE}
    -DVCPKG_TARGET_TRIPLET=${VCPKG_TARGET_TRIPLET} -Dblasfeo_DIR=${TRAJOPT_PIQP_BLASFEO_ROOT}/share/cmake/blasfeo
    ${PIQP_CONSUMER_FIND_ARGS} --test-command piqp_blasfeo_consumer)

if(WIN32)
  set_tests_properties(
    piqp_blasfeo_consumer
    PROPERTIES
      ENVIRONMENT_MODIFICATION
      "PATH=path_list_prepend:${TRAJOPT_PIQP_BLASFEO_ROOT}/bin;PATH=path_list_prepend:${CMAKE_INSTALL_PREFIX}/bin")
endif()
