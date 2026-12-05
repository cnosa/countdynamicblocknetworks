# CMake generated Testfile for 
# Source directory: C:/Users/carlo/OneDrive/Documents/countdynamicblocknetworks
# Build directory: C:/Users/carlo/OneDrive/Documents/countdynamicblocknetworks/build
# 
# This file includes the relevant testing commands required for 
# testing this directory and lists subdirectories to be tested as well.
if(CTEST_CONFIGURATION_TYPE MATCHES "^([Dd][Ee][Bb][Uu][Gg])$")
  add_test(PolyaGammaTest "C:/Users/carlo/OneDrive/Documents/countdynamicblocknetworks/build/Debug/test_polya_gamma.exe")
  set_tests_properties(PolyaGammaTest PROPERTIES  _CMAKE_TEST_BUILD_DEPENDS "C:/Users/carlo/OneDrive/Documents/countdynamicblocknetworks/build/Debug/test_polya_gamma.exe" _BACKTRACE_TRIPLES "C:/Users/carlo/OneDrive/Documents/countdynamicblocknetworks/CMakeLists.txt;28;add_test;C:/Users/carlo/OneDrive/Documents/countdynamicblocknetworks/CMakeLists.txt;0;")
elseif(CTEST_CONFIGURATION_TYPE MATCHES "^([Rr][Ee][Ll][Ee][Aa][Ss][Ee])$")
  add_test(PolyaGammaTest "C:/Users/carlo/OneDrive/Documents/countdynamicblocknetworks/build/Release/test_polya_gamma.exe")
  set_tests_properties(PolyaGammaTest PROPERTIES  _CMAKE_TEST_BUILD_DEPENDS "C:/Users/carlo/OneDrive/Documents/countdynamicblocknetworks/build/Release/test_polya_gamma.exe" _BACKTRACE_TRIPLES "C:/Users/carlo/OneDrive/Documents/countdynamicblocknetworks/CMakeLists.txt;28;add_test;C:/Users/carlo/OneDrive/Documents/countdynamicblocknetworks/CMakeLists.txt;0;")
elseif(CTEST_CONFIGURATION_TYPE MATCHES "^([Mm][Ii][Nn][Ss][Ii][Zz][Ee][Rr][Ee][Ll])$")
  add_test(PolyaGammaTest "C:/Users/carlo/OneDrive/Documents/countdynamicblocknetworks/build/MinSizeRel/test_polya_gamma.exe")
  set_tests_properties(PolyaGammaTest PROPERTIES  _CMAKE_TEST_BUILD_DEPENDS "C:/Users/carlo/OneDrive/Documents/countdynamicblocknetworks/build/MinSizeRel/test_polya_gamma.exe" _BACKTRACE_TRIPLES "C:/Users/carlo/OneDrive/Documents/countdynamicblocknetworks/CMakeLists.txt;28;add_test;C:/Users/carlo/OneDrive/Documents/countdynamicblocknetworks/CMakeLists.txt;0;")
elseif(CTEST_CONFIGURATION_TYPE MATCHES "^([Rr][Ee][Ll][Ww][Ii][Tt][Hh][Dd][Ee][Bb][Ii][Nn][Ff][Oo])$")
  add_test(PolyaGammaTest "C:/Users/carlo/OneDrive/Documents/countdynamicblocknetworks/build/RelWithDebInfo/test_polya_gamma.exe")
  set_tests_properties(PolyaGammaTest PROPERTIES  _CMAKE_TEST_BUILD_DEPENDS "C:/Users/carlo/OneDrive/Documents/countdynamicblocknetworks/build/RelWithDebInfo/test_polya_gamma.exe" _BACKTRACE_TRIPLES "C:/Users/carlo/OneDrive/Documents/countdynamicblocknetworks/CMakeLists.txt;28;add_test;C:/Users/carlo/OneDrive/Documents/countdynamicblocknetworks/CMakeLists.txt;0;")
else()
  add_test(PolyaGammaTest NOT_AVAILABLE)
endif()
