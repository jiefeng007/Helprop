cmake_minimum_required(VERSION 3.13)
project(HelProp)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(NLOPT_ROOT "" CACHE PATH "Root directory of an NLOpt installation")
set(HELPROP_EXTERN_BUILD_DIR "${PROJECT_SOURCE_DIR}/extern/build" CACHE PATH "Build location for bundled dependencies")
set(HELPROP_EXTERN_INSTALL_DIR "${PROJECT_SOURCE_DIR}/extern" CACHE PATH "Install location for bundled dependencies")
set(HELPROP_BUILD_JOBS "2" CACHE STRING "Parallel build jobs for bundled dependencies")

SET(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${PROJECT_SOURCE_DIR}/lib)
SET(CMAKE_BUILD_RPATH "${HELPROP_EXTERN_INSTALL_DIR}/lib;${HELPROP_EXTERN_INSTALL_DIR}/lib64")
SET(CMAKE_MODULE_PATH ${PROJECT_SOURCE_DIR}/CMakeModules)
FIND_PACKAGE(NLOPT QUIET)
if(NLOPT_FOUND)
  ADD_COMPILE_DEFINITIONS(HELPROP_HAVE_NLOPT)
  INCLUDE_DIRECTORIES(${NLOPT_INCLUDE_DIRS})
endif()
SET(CMAKE_BUILD_WITH_INSTALL_RPATH ON)
SET(CMAKE_INSTALL_RPATH "$ORIGIN;$ORIGIN/lib")
SET(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(HELPROP_REUSE_EXTERN "Use previously installed BSON and reflect-cpp" OFF)
if(NOT HELPROP_REUSE_EXTERN)
FIND_PROGRAM(BASH_EXECUTABLE bash)
IF(NOT BASH_EXECUTABLE)
  MESSAGE(FATAL_ERROR "Bash is required to build bundled dependencies (extern/install_extern.sh).")
ENDIF()
EXECUTE_PROCESS(
  COMMAND ${CMAKE_COMMAND} -E env
    "HELPROP_EXTERN_BUILD_DIR=${HELPROP_EXTERN_BUILD_DIR}"
    "HELPROP_EXTERN_INSTALL_DIR=${HELPROP_EXTERN_INSTALL_DIR}"
    "HELPROP_BUILD_JOBS=${HELPROP_BUILD_JOBS}"
    ${BASH_EXECUTABLE} ${PROJECT_SOURCE_DIR}/extern/install_extern.sh
  WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
  RESULT_VARIABLE EXTERN_INSTALL_RESULT
)
IF(NOT "${EXTERN_INSTALL_RESULT}" STREQUAL "0")
  MESSAGE(FATAL_ERROR "Building bundled dependencies failed: ${EXTERN_INSTALL_RESULT}")
ENDIF()
endif()
INCLUDE_DIRECTORIES(${HELPROP_EXTERN_INSTALL_DIR}/include)
INCLUDE_DIRECTORIES(${HELPROP_EXTERN_INSTALL_DIR}/include/libbson-1.0)
FIND_LIBRARY(libbson bson-1.0 PATHS ${HELPROP_EXTERN_INSTALL_DIR} PATH_SUFFIXES lib64 lib)
FIND_LIBRARY(reflectcpp reflectcpp PATHS ${HELPROP_EXTERN_INSTALL_DIR} PATH_SUFFIXES lib64 lib)
MESSAGE(STATUS ${HELPROP_EXTERN_INSTALL_DIR}/lib64)
MESSAGE(STATUS "libbson: ${libbson}")
MESSAGE(STATUS "reflectcpp: ${reflectcpp}")

ADD_SUBDIRECTORY(${PROJECT_SOURCE_DIR}/docopt)
INCLUDE_DIRECTORIES(${PROJECT_SOURCE_DIR}/docopt)
INCLUDE_DIRECTORIES(${PROJECT_SOURCE_DIR}/src)


IF (PROFILE_DEBUG)
  SET(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O0 -pg")
ELSEIF (CMAKE_BUILD_TYPE STREQUAL "Debug")
  SET(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O0 -g")
ELSE()
  SET(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O2")
ENDIF()
MESSAGE(STATUS "CMAKE_CXX_FLAGS: ${CMAKE_CXX_FLAGS}")

ADD_LIBRARY(helprop_lib SHARED src/particle.cc src/HCS.cc src/IO.cc src/fcache.cc src/newton_solver.cc src/root_finding.cc src/loginterp.cc src/NDIndex.cc src/KDInterp.cc src/hcs_interp.cc)
SET_TARGET_PROPERTIES(helprop_lib PROPERTIES OUTPUT_NAME helprop)
TARGET_LINK_LIBRARIES(helprop_lib docopt ${reflectcpp} ${libbson} ${NLOPT_LIBRARIES})

ADD_LIBRARY(helprop4externel SHARED src/particle.cc src/HCS.cc src/fcache.cc src/newton_solver.cc src/root_finding.cc)
TARGET_LINK_LIBRARIES(helprop4externel ${NLOPT_LIBRARIES})

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${PROJECT_SOURCE_DIR})

FOREACH(var HelProp IOTest ParticleTest KinematicsTest gen_HCS_distance_map)
  ADD_EXECUTABLE(${var} src/${var}.cc)
  TARGET_LINK_LIBRARIES(${var} docopt helprop_lib ${reflectcpp} ${libbson})
ENDFOREACH()

ENABLE_TESTING()
ADD_TEST(NAME KinematicsTest COMMAND KinematicsTest)
ADD_TEST(NAME IOTest COMMAND IOTest)
ADD_TEST(NAME HelPropHelp COMMAND HelProp --help)
ADD_TEST(NAME ParticleTestHelp COMMAND ParticleTest --help)

ADD_EXECUTABLE(get_HCS_distance_test src/get_HCS_distance_test.cc src/particle.cc src/IO.cc src/fcache.cc src/newton_solver.cc src/root_finding.cc src/HCS.cc src/NDIndex.cc src/KDInterp.cc src/hcs_interp.cc)
TARGET_LINK_LIBRARIES(get_HCS_distance_test docopt ${NLOPT_LIBRARIES} ${reflectcpp} ${libbson})
