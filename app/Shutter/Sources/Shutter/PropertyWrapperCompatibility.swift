import SwiftUI

// Building with the Command Line Tools alone: Apple's SwiftUIMacros compiler plugin
// (libSwiftUIMacros.dylib) ships only with full Xcode, so the macro spellings of
// SwiftUI's dynamic properties (State, Binding, Environment, FocusState, AppStorage,
// Namespace) cannot be expanded there. The underlying property-wrapper types are still
// public and fully supported, so the views use these aliases instead. They resolve to
// exactly the same SwiftUI types; Xcode builds behave identically.
typealias ViewState<Value> = SwiftUI.State<Value>
typealias ViewBinding<Value> = SwiftUI.Binding<Value>
typealias ViewEnvironment<Value> = SwiftUI.Environment<Value>
typealias ViewFocusState<Value: Hashable> = SwiftUI.FocusState<Value>
typealias ViewAppStorage<Value> = SwiftUI.AppStorage<Value>
typealias ViewNamespace = SwiftUI.Namespace
