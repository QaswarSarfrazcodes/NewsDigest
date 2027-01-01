@echo off
REM Windows build with MS-MPI. Install msmpisetup.exe AND msmpisdk.msi first.
REM Run this from "x64 Native Tools Command Prompt for VS" (Visual Studio Community).
REM MSMPI_INC and MSMPI_LIB64 are set by the MS-MPI SDK installer (open a new terminal after installing).

cl /nologo /O2 /EHsc /std:c++17 src\serial.cpp /Fe:newsdigest_serial.exe
cl /nologo /O2 /EHsc /std:c++17 /openmp src\parallel.cpp /I "%MSMPI_INC%" /Fe:newsdigest_parallel.exe /link /LIBPATH:"%MSMPI_LIB64%" msmpi.lib

REM Test:  mpiexec -n 2 newsdigest_parallel.exe ..\data\bbc.tsv out.json -k 5
