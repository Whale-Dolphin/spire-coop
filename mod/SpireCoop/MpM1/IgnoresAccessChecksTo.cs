// Allows CoreCLR (.NET 9) to skip visibility checks on sts2.dll when compiled against
// SpireHost's compile-time publicized reference assembly (MIT, Copyright (c) 2026 YuuLuo).
// TODO(实机核实): Risk R1 -- verify STS2's ModLoader AssemblyLoadContext honors
// IgnoresAccessChecksTo("sts2") on Windows without throwing FieldAccessException.

using System;
using System.Runtime.CompilerServices;

[assembly: IgnoresAccessChecksTo("sts2")]

namespace System.Runtime.CompilerServices
{
    [AttributeUsage(AttributeTargets.Assembly, AllowMultiple = true)]
    internal sealed class IgnoresAccessChecksToAttribute : Attribute
    {
        public string AssemblyName { get; }
        public IgnoresAccessChecksToAttribute(string assemblyName) => AssemblyName = assemblyName;
    }
}
