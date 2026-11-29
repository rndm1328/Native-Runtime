@echo off
rem Builds pixrecords.exe next to this file with the Visual Studio 2022 build tools and the PIX
rem API of the installed PIX (PIX=<its folder>, default 2611.19). pixapi.dll is found at run time
rem through PATH: set PATH=%PIX%;%PATH% before running pixrecords.
rem
rem pixlite.h is made here from the installed PixApi.h, not kept in the repository: PixApi.h
rem without its DirectX dump-file part, whose types need a newer Agility SDK d3d12.h than the
rem Windows SDK's (those few types are declared as placeholders; this tool never uses them).
if "%PIX%"=="" set PIX=C:\Program Files\Microsoft PIX\2611.19
cd /d "%~dp0"
powershell -NoProfile -Command ^
  "$h = Get-Content -Raw (Join-Path $env:PIX 'include\PixApi.h');" ^
  "$i = $h.IndexOf('extern \"C\"'); $j = $h.LastIndexOf('#endif');" ^
  "$o = '#pragma once', '#include \"oaidl.h\"', '#include \"ocidl.h\"', '#include <d3d12.h>'," ^
  "  'struct D3D12_APPLICATION_DESC { LPCWSTR a, b, c; UINT64 d, e; };'," ^
  "  'enum D3D12_DUMP_FILE_DRIVER_OPTIONS : UINT32 {};', 'struct D3D12_RESOURCE_DESC2;';" ^
  "$o += 'PixApiTypes','PixApiCommonInterfaces','PixApiShaderInterfaces','PixApiGpuCaptureInterfaces','PixApiDeviceInterfaces','PixApiPipelineInterfaces' | %% { '#include \"' + $_ + '.h\"' };" ^
  "Set-Content -Encoding ascii pixlite.h ($o + $h.Substring($i, $j - $i))" || exit /b 1
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
cd /d "%~dp0"
cl /nologo /EHsc /std:c++17 /O2 /W3 /I "%PIX%\include" pixrecords.cpp /link /LIBPATH:"%PIX%\lib" PixApi.lib ole32.lib advapi32.lib
