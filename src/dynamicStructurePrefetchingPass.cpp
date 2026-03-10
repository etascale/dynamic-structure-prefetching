#include "llvm/ADT/Statistic.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/IR/Function.h"
#include "llvm/Transforms/Scalar.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/InstrTypes.h"
#include "llvm/IR/Instruction.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Dominators.h"
#include "llvm/Transforms/Utils/LoopSimplify.h"
#include "llvm/Transforms/Utils/Cloning.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Transforms/Utils.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/DebugInfo.h"
#include "llvm/Pass.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Metadata.h"
#include "llvm/IR/Type.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/IR/Verifier.h"
#include "llvm/IR/CFG.h"

#include <map>
#include <algorithm>
#include <memory>
#include <vector>

#if defined(DSP_HAS_SPDLOG) && DSP_HAS_SPDLOG
#include <spdlog/spdlog.h>
#include <spdlog/sinks/basic_file_sink.h>
#include <spdlog/sinks/stdout_color_sinks.h>
#endif

//To be safe, this requires loop-simplify, loop-simplifycfg and unify-loop-exits to be executed before

using namespace llvm;

#define DEBUG_TYPE "dynamicStructurePrefetchingPass"

static cl::opt<std::string>
targetIdentification("target-identification", cl::Hidden, cl::init("heuristic"),
               cl::desc("Target identification method, among {heuristic, annotatedIR}"));

static cl::opt<bool>
dumpDetailedPhiFailures("dump-detailed-phi-failures", cl::Hidden, cl::init(false),
               cl::desc("Emit detailed PHI state dumps when validation fails"));

static cl::opt<bool>
enableDebugLogging("enable-debug-logging", cl::Hidden, cl::init(false),
               cl::desc("Enable debug-level logging for the dynamicStructurePrefetchingPass"));

namespace 
{
#if defined(DSP_HAS_SPDLOG) && DSP_HAS_SPDLOG
  using PassLogger = spdlog::logger;

  std::shared_ptr<PassLogger> createLogger()
  {
    if (std::shared_ptr<PassLogger> existingLogger = spdlog::get("multi_sink"))
    {
      existingLogger->set_level(enableDebugLogging ? spdlog::level::debug : spdlog::level::info);
      return existingLogger;
    }

    auto console_sink = std::make_shared<spdlog::sinks::stdout_color_sink_mt>();
    console_sink->set_pattern("[%Y-%m-%d %H:%M:%S] [%^%n%$] [%^%l%$] %v");

    auto file_sink = std::make_shared<spdlog::sinks::basic_file_sink_mt>("logfile.log", true);
    file_sink->set_pattern("[%Y-%m-%d %H:%M:%S] [%n] [%l] %v");

    std::vector<spdlog::sink_ptr> sinks {console_sink, file_sink};
    std::shared_ptr<PassLogger> passLogger =
      std::make_shared<PassLogger>("multi_sink", sinks.begin(), sinks.end());
    passLogger->set_level(enableDebugLogging ? spdlog::level::debug : spdlog::level::info);

    spdlog::register_logger(passLogger);
    return passLogger;
  }
#else
  class PassLogger
  {
  public:
    template <typename... Args>
    void debug(Args&&...)
    {
    }

    template <typename... Args>
    void info(Args&&...)
    {
    }

    template <typename... Args>
    void error(Args&&...)
    {
    }
  };

  std::shared_ptr<PassLogger> createLogger()
  {
    return std::make_shared<PassLogger>();
  }
#endif

  std::string typeToString(Type *type)
  {
    if (!type)
      return "<null>";

    std::string typeStr;
    llvm::raw_string_ostream typeStream(typeStr);
    type->print(typeStream);
    return typeStr;
  }

  struct dynamicStructurePrefetchingPass : public ModulePass 
  {
    static char ID; // Pass identification, replacement for typeid
    std::shared_ptr<PassLogger> logger;
    unsigned directPrefetchInsertions = 0;
    unsigned coroutinePrefetchInsertions = 0;
    dynamicStructurePrefetchingPass() : ModulePass(ID), logger(createLogger()) {}
    void getAnalysisUsage(AnalysisUsage &AU) const override 
    {
      AU.addRequired<LoopInfoWrapperPass>();
      //AU.addRequiredID(LoopSimplifyID); should be used because it's mandatory to have only one header and one latch per loop but sometimes crashes with it and is part of O3 anyway
    }

    std::vector<Value *> getSrcVar(GetElementPtrInst * gepI, Loop * L)
    {//Gathers the operands of the gep instruction gepI that are not constant among the loop L
      std::vector<Value*> res;
      bool skipFirst = true;
      for (Value * op : gepI->operands())
      {
        if (skipFirst)
        {//This is because we want to know if the getelementptr is using a variable as a stride to get the address
        //we ignore the starting address of the getelementptr
          skipFirst = false;
          continue;
        }
        if (L->isLoopInvariant(op)) continue;
        res.push_back(op);
      }
      return res;
    }

    bool contains(std::vector<MDNode *>& vect, MDNode * mdn)
    {//checks if mdn is inside vect
      for (MDNode * mdNode : vect)
        if (mdNode == mdn) return true;
      return false;
    }

    bool contains(std::vector<Value *>& vect, Value * v)
    {//checks if v is inside vect
      for (Value * val : vect)
        if (val == v) return true;
      return false;
    }

    bool contains(std::vector<Instruction *>& vect, Instruction * I)
    {//checks if I is inside vect
      for (Value * i : vect)
        if (i == I) return true;
      return false;
    }

    bool contains(std::vector<StoreInst *>& vect, StoreInst * S)
    {//checks if S is inside vect
      for (Value * s : vect)
        if (s == S) return true;
      return false;
    }

    bool contains(std::vector<Function *>& vect, Function * f)
    {//checks if f is inside vect
      for (Function * fun : vect)
        if (fun == f) return true;
      return false;
    }

    bool contains(std::vector<BasicBlock *>& vect, BasicBlock * bb)
    {//checks if bb is inside vect
      for (BasicBlock * BB : vect)
        if (BB == bb) return true;
      return false;
    }

    bool contains(std::vector<BasicBlock*>& vect, Value * v)
    {//checks if v is inside one of the BasicBlocks of vect
      for (BasicBlock* BB : vect)
        for (Instruction & I : *BB)
          if (&I == v)
            return true;
      return false;
    }

    bool contains(std::vector<Loop*>& loops, BasicBlock * BB)
    {//checks if BB is a block of one of the loops in loops
      for (Loop * L : loops)
      {
        if (L->contains(BB))
          return true;
      }
      return false;
    }

    std::vector<Function *> findCalledFunctions(Module& M)
    {//Computes a vector of the functions inside the module that are called
    //to ignore defined functions that are useless.
    //The traversal is rooted at main, but main itself is not transformed later on.
    //The important heuristic exclusions are helper functions reached from this traversal,
    //not main itself.
      std::vector<Function*> calledFunctions;
      for(Module::iterator f = M.begin(), fend = M.end(); f != fend; ++f)
      {//We look for main because it's always the first function executed
        if ((*f).getName() != "main") continue;
        std::vector<Function *> lastAdded;
        lastAdded.push_back(&(*f));
        calledFunctions.push_back(&(*f));
        while (!lastAdded.empty())
        {//we iterate in a DFS manner in the call graph of the called functions
        //to fill our return vector
          std::vector<Function*> addedThisIteration;
          for (Function * fun : lastAdded)
          {
            for (BasicBlock & B : *fun)
            {
              for (Instruction & I : B)
              {
                if (CallBase * callBase = dyn_cast<CallBase>(&I))
                {
                  Function *calledFunction = callBase->getCalledFunction();
                  if (calledFunction && !contains(calledFunctions, calledFunction))
                  {
                    addedThisIteration.push_back(calledFunction);
                    calledFunctions.push_back(calledFunction);
                  }
                  if (calledFunction && calledFunction->getName() == "pthread_create")
                  {
                    Value *secondArg = callBase->getArgOperand(2);
                    if (Function* callbackFunction = dyn_cast<Function>(secondArg)) 
                    {
                      // If the second argument is a function, add it to calledFunctions
                      if (callbackFunction && !contains(calledFunctions, callbackFunction)) 
                      {
                        addedThisIteration.push_back(callbackFunction);
                        calledFunctions.push_back(callbackFunction);
                      }
                    }
                  }
                }
              }
            }
        }
          lastAdded = addedThisIteration;
        }
      }
      return calledFunctions;
    }

    int nbInstrInLoop(Loop * L)
    {//Counts the number of instructions inside the loop
      int count = 0;
      for (BasicBlock * BB : L->getBlocks())
      {
        for (Instruction & I : *BB)
        {
          count++;
        }
      }
      return count;
    }

    std::vector<Value *> getVarsDefinedInLoop(Loop * L)
    {//Gathers the values that are defined inside the loop
      std::vector<Value *> res;
      for (BasicBlock * B : L->getBlocks())
        for (Instruction & I : *B)
          if (Value * v = dyn_cast<Instruction>(&I))
            if (!contains(res, v))
              res.push_back(v);
      return res;
    }

    std::vector<Value *> getVarsStoredToInLoop(Loop * L)
    {//Gathers the values that are being stored to inside the loop
      std::vector<Value *> res;
      for (BasicBlock * B : L->getBlocks())
        for (Instruction & I : *B)
          if (StoreInst * store = dyn_cast<StoreInst>(&I))
          {
            Value * storeAddr = store->getOperand(1);
            if (!contains(res, storeAddr))
              res.push_back(storeAddr);
          }
      return res;
    }

    std::vector<Instruction*> findDelinquentLoads(Loop * L, std::vector<Value*>& defInLoop, std::vector<Loop*>& subLoops, std::vector<MDNode*> targetMDs)
    {//Gathers the delinquent loads (function to be redefined if willing to change the heuristic)
      std::map<Value*, Instruction*> delinquentMap;
      std::vector<Instruction*> delinquentLoads;
      if (targetIdentification == "annotatedIR")
      {//In that case we do not use the heuristic
        logger->debug("      Processing annotated targets");
        for (BasicBlock * BB : L->getBlocks())
        {
          for (Instruction & I : *BB)
          {
            SmallVector<std::pair<unsigned, MDNode *>, 4> MDs;
            I.getAllMetadata(MDs);
            for (std::pair<unsigned, MDNode*> mdPair : MDs) {
              if (contains(targetMDs, mdPair.second)) {
                std::string instructionStr;
                llvm::raw_string_ostream rso(instructionStr);
                I.print(rso);
                if (!isa<LoadInst>(&I)) {
                  logger->debug("        \033[33mIgnoring annotated non-load instruction: {}\033[0m", rso.str());
                  continue;
                }
                logger->debug("        \033[32mAdding delinquent load: {}\033[0m", rso.str());
                delinquentLoads.push_back(&I);
              }
            }
          }
        }
        logger->debug("      Processed all annotated targets");
        return delinquentLoads;
      }
      //otherwise we use the heuristic (this part is to be redefined if we want to change the heuristic)
      logger->debug("      Processing heuristic targets");
      for(BasicBlock *BB : L->getBlocks())
      {
        if (contains(subLoops, BB))
          continue; //We don't want to consider the same load twice,
          //so we consider it only as part of the deep most loop
        for (Instruction & I : *BB)
        {
          std::string instructionStr;
          llvm::raw_string_ostream rso(instructionStr);
          I.print(rso);
          if (LoadInst * li = dyn_cast<LoadInst>(&I))
          {
            Value * v = li->getOperand(0);
            if (GetElementPtrInst * gepI = dyn_cast<GetElementPtrInst>(v))
            {
              Value * op0 = gepI->getOperand(0);
              std::vector<Value *> sourceVariables = getSrcVar(gepI, L);
              if (sourceVariables.empty() && !delinquentMap.contains(op0) && contains(defInLoop, op0))
              {
                //Then the getelementptr uses only constants to stride from the address op0
                //So it loads op0 and its surroundings
                delinquentMap.insert({op0, &I});
                delinquentLoads.push_back(&I);
                logger->debug("        \033[32mAdding delinquent load: {} (op0 constant stride)\033[0m", rso.str());
              }
              else if (!sourceVariables.empty() && !delinquentMap.contains(v))
              {
                //here it uses a variable to stride away from the start address op0 of the getelementptr
                //so we want to check if that stride is defined in the loop, otherwise it's constant among the loop
                //so for us it's as if it was constant
  
                for (Value * val : sourceVariables)
                {
                  if (contains(defInLoop, val))
                  {
                    delinquentMap.insert({v, &I});
                    delinquentLoads.push_back(&I);
                    logger->debug("        \033[32mAdding delinquent load: {} (op0 stride defined in loop)\033[0m", rso.str());
                    break;
                  }
                }
              }
            }
            else if (!delinquentMap.contains(v) && contains(defInLoop, v))
            {//Then it is constant if not defined in the loop
              delinquentMap.insert({v, &I});
              delinquentLoads.push_back(&I);
              logger->debug("        \033[32mAdding delinquent load: {} (not defined in loop)\033[0m", rso.str());
            }
          }
        }
      }
      logger->debug("      Processed all heuristic targets");
      return delinquentLoads;
    }

    bool isBefore(Instruction * i, Instruction * j, Loop * L)
    {//Returns true if i is necessarily executed before j inside a loop iteration of L
    //If i and j are in distinct branches of a "if" then it'll return false
    //So this is not antisymmetric
      //If both are in the same block, a builtin function exists
      if (i->getParent() == j->getParent())
        return i->comesBefore(j);
      else
      {//We do a DFS through the succesors of i's parent, stopping when arriving
      //on the loop header without finding j because then j is before i
      //We also ignore already seen blocks to avoid looping indefinitely if L contains another loop
        std::vector<BasicBlock *> successors = {i->getParent()};
        std::vector<BasicBlock*> seen = {i->getParent()};
        while (!successors.empty())
        {
          BasicBlock * b = successors.back();
          for (Instruction & I : *b)
          {//We check if b contains j
            if (&I == j) return true;
          }
          successors.pop_back();
          for (int i = 0; i < b->getTerminator()->getNumSuccessors(); i++)
          {//We add the not already seen successors to continue the DFS
            BasicBlock * bl = b->getTerminator()->getSuccessor(i);
            if (L->getHeader() != bl && L->contains(bl) && !contains(seen, bl))
            {
              successors.push_back(bl);
              seen.push_back(bl);
            }
          }
        }
        return false;
      }
    }

    bool isBetween(Instruction * i, Instruction * j, Instruction * k, Loop * L)
    {//Returns true if i is between j and k (either in a loop iteration i is executed before j which is executed before k: left of the ||
    //or i is executed before j then in the next loop iteration k is executed before both: mid of the ||
    //or i is executed last and in the next loop iteration j will be executed then k: right of the ||)
      return (isBefore(i, k, L) && isBefore(j, k, L) && isBefore(j, i, L)) || (isBefore(i, j, L) && isBefore(k, j, L) && isBefore(k, i, L)) || (isBefore(j, k, L) && isBefore(k, i, L) && isBefore(j, i, L));
    }

    Instruction * getLastArg(std::vector<Value*> coroArgs, Loop * L)
    {//Returns the latest executed instruction among coroArgs in a loop iteration of L
    //to find the insertion point of the coroutine call
      Instruction * max = NULL;
      for (int i = 0; i < coroArgs.size(); i++)
      {
        if (Instruction* I = dyn_cast<Instruction>(coroArgs[i]))
        {
          if (max == NULL || (!L->contains(max) && L->contains(I)) || isBefore(max, cast<Instruction>(I), L))
            max = I;
        }
      }
      return max;
    }

    Instruction * getFirstInst(std::vector<Instruction*> instructions, Loop * L)
    {//Returns the first executed instruction of instructions in a loop iteration of L
      Instruction * min = NULL;
      for (int i = 0; i < instructions.size(); i++)
      {
        if (min == NULL || isBefore(instructions[i], min, L))
          min = instructions[i];
      }
      return min;
    }

    Value* resolvePrefetchAddress(const std::vector<Instruction*>& dependencies,
                                  std::map<Value*, Value*>& ValMap,
                                  Loop* L,
                                  Instruction* target)
    {
      // Primary resolution: use the second-to-last dependency from ValMap (current approach)
      if (dependencies.size() >= 2) {
        Value* baseAddr = dependencies[dependencies.size()-2];
        if (ValMap.contains(baseAddr)) {
          return ValMap[baseAddr];
        }

        // Handle PHINode case: use the loop latch incoming for next-iteration computation
        if (PHINode* pn = dyn_cast<PHINode>(baseAddr)) {
          if (L && L->getLoopLatch()) {
            return pn->getIncomingValueForBlock(L->getLoopLatch());
          }
        }

        // Handle loop-invariant values (Arguments, Globals, Constants)
        // Check if baseAddr is an instruction and if it's outside the loop
        if (Instruction* baseInst = dyn_cast<Instruction>(baseAddr)) {
          if (!L || !L->contains(baseInst->getParent())) {
            // For loop-invariant values, try to find the cloned computation chain
            // Look for any cloned instruction that uses this value
            for (const auto& pair : ValMap) {
              if (Instruction* clonedInst = dyn_cast<Instruction>(pair.second)) {
                for (Value* op : clonedInst->operands()) {
                  if (op == baseAddr) {
                    return pair.second; // Return the cloned equivalent
                  }
                }
              }
            }
            // If no cloned equivalent found, use the original value
            return baseAddr;
          }
        } else {
          // For non-instructions (Arguments, Globals, Constants), try to find cloned equivalent
          for (const auto& pair : ValMap) {
            if (Instruction* clonedInst = dyn_cast<Instruction>(pair.second)) {
              for (Value* op : clonedInst->operands()) {
                if (op == baseAddr) {
                  return pair.second; // Return the cloned equivalent
                }
              }
            }
          }
          // If no cloned equivalent found, use the original value
          return baseAddr;
        }
      }

      // Fallback: return null if no suitable address found
      return nullptr;
    }

    struct diamondInfo
    {
      BasicBlock * entry;
      BasicBlock * exit;
      std::vector<BasicBlock*> diamond;
    };

    struct diamondInfo findTargetDiamond(Instruction * target, DominatorTree& DT, BasicBlock * loopLatch, Loop* L)
    {
      //Returns an empty vector if it's not part of a diamond
      //First we check if it's the case
      bool partOfDiamond =  !(DT.dominates(target->getParent(), loopLatch) || loopLatch == target->getParent()); //for this check if dominates the end of the loop
      //diamond: start at the first block (going up in the preds) that dominates the end of the loop
      //ends at the first block (going down in the succs) that dominates the end of the loop
      if (!partOfDiamond) return {};
      std::vector<BasicBlock *> diamond;
      BasicBlock * diamondEntry = DT.findNearestCommonDominator(loopLatch, target->getParent());
      BasicBlock * diamondExit = target->getParent();
      std::vector<BasicBlock*> toExplore = {diamondExit};
      std::vector<BasicBlock*> seen = toExplore;
      while (!DT.dominates(diamondExit, loopLatch))
      {//DFS through the successors of target's block until reaching a block which dominates the latch
        for (auto it = succ_begin(diamondExit), et = succ_end(diamondExit); it != et; it++)
        {
          if (contains(seen, *it))
            continue;
          toExplore.push_back(*it);
          seen.push_back(*it);
        }
        diamondExit = toExplore.back();
        toExplore.pop_back();
      }
      //We have the delimiters of the diamond, we need to compute all the inside, we can do another DFS
      //starting from the entry
      toExplore = {diamondEntry};
      seen = toExplore;
      while (!toExplore.empty())
      {
        BasicBlock * BB = toExplore.back();
        toExplore.pop_back();
        diamond.push_back(BB);
        for (auto it = succ_begin(BB), et = succ_end(BB); it != et; it++)
        {
          if (!contains(diamond, *it) && !contains(seen, *it) && diamondExit != *it && L->contains(*it))
          {
            toExplore.push_back(*it);
            seen.push_back(*it);
          }
        }
      }
      struct diamondInfo diamInf;
      diamInf.diamond = diamond;
      diamInf.entry = diamondEntry;
      diamInf.exit = diamondExit;
      return diamInf;
    }

    bool cannotCreateCoroutine(Loop * L, DominatorTree& DT, std::vector<BasicBlock*>& coroutineBlocks, BasicBlock * diamEntry, std::vector<Value*>& coroArgs, Instruction * lastArg, Instruction* target)
    {
      //If the diamEntry has phis, we need to pass them as args and so we will most likely not be timely
      for (PHINode & pn : diamEntry->phis()){
        logger->debug("          diamEntry has phis, coroutine will likely not be timely");
        return true;
      }

      for (Value * v : coroArgs)
        if (Instruction * I = dyn_cast<Instruction>(v))
          if (I->getParent() != L->getHeader() && L->contains(I->getParent())){
            logger->debug("          coroutine args not in header, coroutine will likely not be timely");
            return true;//if not, the prefetch will be done relatively late so we don't do it
          }
            
      //We verify that the diamond doesn't have a write instruction that the target doesn't dominate and that
      //can be used before the diamEntry, otherwise we cannot build the coroutine safely (the writes risk affecting
      //the application's execution as we'll make the computations in advance)

      for (BasicBlock * BB : coroutineBlocks)
      {
        if (DT.dominates(target->getParent(), BB)) continue;
        for (Instruction & I : *BB)
        {
          Value * storedTo = NULL;
          if (StoreInst * s = dyn_cast<StoreInst>(&I))
            storedTo = s->getOperand(1);
          else if (MemSetInst * m = dyn_cast<MemSetInst>(&I))
            storedTo = m->getArgOperand(0);
          if (!storedTo) continue;

          // We iterate over all the users of storedTo and check if any of the instructions
          // prevent the creation of a coroutine
          for (User * U : storedTo->users())
          {
            if (Instruction * UI = dyn_cast<Instruction>(U))
            {
              if (BB != diamEntry && isBefore(UI, &I, L) && isBefore(lastArg, UI, L)){
                // The user instruction is executed before the write instruction and before the last
                // argument of the coroutine, it is unsafe to create the coroutine as the written value
                // may be used prematurely altering the program's behaviour
                logger->debug("          Unsafe use before the coroutine entry, not safe to create coroutine");
                return true;//may be used before coroutine and the writing operation isn't in the header
                //so we cannot move it
              }
              if (isBefore(&I, UI, L) && contains(coroutineBlocks, UI->getParent())){
                // Write instruction (I) is executed before the user instruction (UI) and the user
                // instruction is in the coroutine blocks, it is unsafe to create the coroutine
                logger->debug("          Unsafe use inside the coroutine, not safe to create coroutine");
                return true;//may be used in coroutine
              }
            }
          }
        }
      }
      return false;
    }

    struct GVarInfo
    {
      std::vector<GlobalVariable*> returnVars;
      std::map<GlobalVariable *, Instruction*> GVarMap;
    };

    struct GVarInfo getGlobalReturnVariables(Module& M, Function * f, std::vector<BasicBlock*>& coroutineBlocks, BasicBlock* diamExit, std::string& coroString)
    {//Creates the global variables used as return values of the coroutine
      std::vector<GlobalVariable*> returnVars = std::vector<GlobalVariable*>();
      std::map<GlobalVariable *, Instruction*> GVarMap;
      int i = 0;
      for (PHINode & p : diamExit->phis())
      {//The phinodes in the diamond exit naturally depend on the diamond's execution
      //so they need to be replaced by a return variable
        Type * t = p.getType();
        M.getOrInsertGlobal(coroString+".return"+std::to_string(i), t);
        GlobalVariable * ret = M.getNamedGlobal(coroString+".return"+std::to_string(i));
        GVarMap.insert({ret, &p});
        ret->setLinkage(GlobalValue::InternalLinkage);
        ret->setAlignment(Align(8));
        ret->setInitializer(Constant::getNullValue(t));
        ret->setConstant(false);
        returnVars.push_back(ret);
        i++;
      }

      i = 0;
      for (PHINode & p : diamExit->phis())
      {//We replace the phiNodes by their corresponding return variable
        replaceUsesOutsideCoro(&p, returnVars[i], coroutineBlocks, f);
        i++;
      }
        
      //We add return variables for every values defined in the coroutine's diamond that are used outside
      //Because the diamond will be removed from the original loop
      for (Instruction * I : coroutineInstructions(coroutineBlocks))
      {
        //We must compute coroutineInstructions because the loop adds instructions
        //and it'd loop infinitely otherwise
        for (User * U : I->users())
        {
          if (!contains(coroutineBlocks, U) && (!(dyn_cast<PHINode>(U)) || !(cast<PHINode>(U)->getParent() == diamExit)))
          {
            M.getOrInsertGlobal(coroString+".return"+std::to_string(i), I->getType());
            GlobalVariable * ret = M.getNamedGlobal(coroString+".return"+std::to_string(i));
            GVarMap.insert({ret, I});
            ret->setLinkage(GlobalValue::InternalLinkage);
            if (LoadInst * li = dyn_cast<LoadInst>(I))
              ret->setAlignment(li->getAlign());
            ret->setInitializer(Constant::getNullValue(I->getType()));
            ret->setConstant(false);
            returnVars.push_back(ret);
            replaceUsesOutsideCoro(I, ret, coroutineBlocks, f);
            i++;
            break;
          }
        }
      }
      struct GVarInfo res;
      res.returnVars = returnVars;
      res.GVarMap = GVarMap;
      return res;
    }

    void sortedInsertion(std::vector<Value*>& vect, Value * val, Loop * L)
    {//We ignore values that are not instructions because the order makes no sense
      if (Instruction * i = dyn_cast<Instruction>(val))
      {//We insert val in vect maintaining the order in which the instructions are executed in the vector
        int ind =0;
        for (std::vector<Value*>::iterator it = vect.begin(); it != vect.end(); it++)
        {
          Value * v = *it;
          if (Instruction * j = dyn_cast<Instruction>(v))
          {
            if (isBefore(i, j, L))
            {
              vect.insert(it, val);
              return;
            }
          }
        }
        vect.push_back(val);
      }
    }

    void sortedInsertion(std::vector<Instruction*>& vect, Instruction * i, Loop * L)
    {//We insert val in vect maintaining the order in which the instructions are executed in the vector
      int ind =0;
      for (std::vector<Instruction*>::iterator it = vect.begin(); it != vect.end(); it++)
      {
        Instruction * j = *it;
        if (isBefore(i,j,L))
        {
          vect.insert(it, i);
          return;
        }
      }
      vect.push_back(i);
    }

    int maxNumberOfInstructionsBetween(Instruction * I, Instruction * target, std::vector<BasicBlock*>& seen, Loop * L)
    {//Returns the maximum possible number of instructions between I and target, used to see if prefetching target right after I
    //can save time
      if (I == target) return 0;
      Instruction * nextInst = I->getNextNonDebugInstruction();
      if (nextInst)
      {
        if (nextInst == target)
          return 0; //we don't count the target nor the lastDependence
        return 1 + maxNumberOfInstructionsBetween(nextInst, target, seen, L);
      }
      else
      {
        int max = 0;
        for (auto it = succ_begin(I->getParent()), et = succ_end(I->getParent()); it != et; it++)
        {
          if (contains(seen, *it))
            return 10;//we have a loop between the prefetch point and the target so we expect
            //the prefetch to be timely
          if (L->contains(*it))
          {
            seen.push_back(*it);
            //The target is a load not a phi node so we can avoid calling on the phi nodes
            //and just count them right now
            int nbPhiNodes = 0;
            for (PHINode & pn : (*it)->phis())
              nbPhiNodes++;
            int tmp = nbPhiNodes + maxNumberOfInstructionsBetween((*it)->getFirstNonPHIOrDbg(), target, seen, L);
            if (tmp > max)
              max = tmp;
          }
        }
        return 1 + max;
      }
    }

    void backwardDFS(Value * v, std::vector<Value*>& defInLoop, std::vector<Instruction*>& seen, Loop * L, Instruction * target, bool ignoreIfs)
    {//does a DFS backward in the dependencies of v to find the instructions that are used for it or that are conflicting stores 
      if (!contains(defInLoop,v)) {
        return;
      }
      BasicBlock * header = L->getHeader();
      if (Instruction * iv = dyn_cast<Instruction>(v))
      {
        if (!contains(seen, iv)) {
          sortedInsertion(seen, iv, L);
        }
      }
      if (PHINode * pn = dyn_cast<PHINode>(v))
      {
        //either the end of an if or an induction variable
        if (header == pn->getParent())
        {
          return;
        }
        else if (ignoreIfs) {
          return; 
        }
        else
        {//then it's the end of an if so we need to take the terminators
          for (Value * val : pn->incoming_values())
          {//Take the values used in the phinode
           //TODO: Should this be val instead of v? v will be the same for every iteration
            if (Instruction * I = dyn_cast<Instruction>(v))
            {
              if (contains(defInLoop,val) && !contains(seen, I) && !L->isLoopInvariant(val))
              {//this considers that we do not leave the loop (may be false if the code has strange gotos)
                sortedInsertion(seen, I, L);
                backwardDFS(val, defInLoop, seen, L, target, ignoreIfs);
              }
            }
          }
          for (int i = 0; i < pn->getNumIncomingValues(); i++)
          {//Take the terminators
            BasicBlock * b = pn->getIncomingBlock(i);
            Instruction * t = b->getTerminator();
            if (!contains(seen,t) && !L->isLoopInvariant(t))
            {
              sortedInsertion(seen, t, L);
              backwardDFS(t, defInLoop, seen, L, target, ignoreIfs);
            }
          }
        }
      }
      else if (Instruction * i = dyn_cast<Instruction>(v))
      {//Then we first  take all non constant operands
        for (Value * op : i->operands())
        {
          if (Instruction * I = dyn_cast<Instruction>(op))
          {
            if (contains(seen, I) || L->isLoopInvariant(op)) continue;
            sortedInsertion(seen, I, L);
            backwardDFS(op, defInLoop, seen, L, target, ignoreIfs);
          }
        }
        if (LoadInst * li = dyn_cast<LoadInst>(i))
        {//Then we also take the instructions that write in the loaded address
          bool isModifiedInLoop = false;
          for (User * u : li->getOperand(0)->users())
          {
            if (StoreInst * s = dyn_cast<StoreInst>(u))
            {
              if (contains(defInLoop,s))
              {
                isModifiedInLoop = true;
                if (!contains(seen, s) && !(isBefore(s, li, L) || isBefore(li, s, L)) && !isBetween(s, li, target, L))
                {
                  sortedInsertion(seen, s, L);
                  backwardDFS(s, defInLoop, seen, L, target, ignoreIfs);
                }
              }
            }
            else if (MemSetInst * m = dyn_cast<MemSetInst>(u))
            {
              if (contains(defInLoop,m))
              {
                isModifiedInLoop = true;
                if (!contains(seen, m) && !(isBefore(m, li, L) || isBefore(li, m, L)) && !isBetween(m, li, target, L))
                {
                  sortedInsertion(seen, m, L);
                  backwardDFS(m, defInLoop, seen, L, target, ignoreIfs);
                }
              }
            }
          }
        }
      }
      return;
    }

    std::vector<PHINode*> findPhiNodes(std::vector<Instruction*>& dependencies)
    {//Returns the phinodes that are in dependencies
      std::vector<PHINode*> res;
      for (Value * v : dependencies)
        if (PHINode * pn = dyn_cast<PHINode>(v))
          res.push_back(pn);
      return res;
    }

    void insert(std::map<BasicBlock *, std::vector<Instruction*>>& res, BasicBlock * key, std::vector<Instruction*> val)
    {
      if (res.contains(key))
        for (Instruction * i : val)
          res[key].push_back(i);
      else
        res.insert({key, val});
    }

    void backwardSearchInBlock(std::vector<Instruction*>& res, BasicBlock * block, Instruction * i)
    {//Gathers in res the dependencies of i that are defined in block
      res.push_back(i);
      for (Value * op : i->operands())
      {
        if (Instruction * opi = dyn_cast<Instruction>(op))
        {
          if (opi->getParent() != block || contains(res, opi)) continue;
          backwardSearchInBlock(res, block, opi);
        }
      }
    }

    std::map<BasicBlock *, std::vector<Instruction*>> backwardSearch(std::vector<BasicBlock *> coroutineBlocks, BasicBlock * start, Instruction * target)
    {//Does a backward search in coroutineBlocks starting from start to find the dependencies of target
      std::map<BasicBlock *, std::vector<Instruction*>> res;
      std::vector<BasicBlock*> toIterate = {start};
      std::vector<BasicBlock*> seen = {start};
      
      while (!toIterate.empty())
      {//Here we take the control dependencies
        BasicBlock * bb = toIterate.back();
        toIterate.pop_back();
        for (auto it = pred_begin(bb), et = pred_end(bb); it != et; it++)
        {
          BasicBlock * pred = *it;
          if (contains(coroutineBlocks, pred) && !contains(seen, pred))
          {
            seen.push_back(pred);
            toIterate.push_back(pred);
            std::vector<Instruction*> tmp;
            backwardSearchInBlock(tmp, pred, pred->getTerminator());
            insert(res, pred, tmp);
          }
        }
      }
      //Then we consider the value dependencies
      std::vector<Instruction *> toConsider = {target};
      std::vector<Instruction *> seenInst = {target};
      if (res.contains(target->getParent()))
        res[target->getParent()].push_back(target);
      else
        res.insert({target->getParent(), {target}});
      while (!toConsider.empty())
      {
        Instruction * I = toConsider.back();
        toConsider.pop_back();
        for (Value * op : I->operands())
        {
          if (Instruction * i = dyn_cast<Instruction>(op))
          {
            if (!contains(coroutineBlocks, op) || contains(seenInst,i)) continue;
            seenInst.push_back(i);
            toConsider.push_back(i);
            if (res.contains(i->getParent()))
              res[i->getParent()].push_back(i);
            else
              res.insert({i->getParent(), {i}});
          }
        }
      }
      return res;
    }

    std::map<BasicBlock *, std::vector<Instruction*>> difference(std::vector<BasicBlock*> coroBlocks, std::map<BasicBlock *, std::vector<Instruction*>> controlInstr)
    {//Computes the instructions that are in coroBlocks but not in controlInstr grouping by basicBlock
      std::map<BasicBlock *, std::vector<Instruction*>> res;
      for (BasicBlock * BB : coroBlocks)
      {
        std::vector<Instruction*> val;
        for (Instruction & I : *BB)
        {
          if (!contains(controlInstr[BB], &I))
            val.push_back(&I);
        }
        res.insert({BB, val});
      }
      return res;
    }

    std::vector<Instruction*> findCommonPart(std::map<BasicBlock *, std::vector<Instruction*>> controlInstructions, BasicBlock* resumingBlc)
    {//Computs the instructions among controlInstructions that are used after resumingBlc
      std::vector<Instruction*> res;

      //First we compute the blocks in the resume part
      std::vector<BasicBlock*> resumePart = {resumingBlc};
      bool finished = false;
      while (!finished)
      {//We build a vector with the whole resumePart (blocks after resumingBlc, including it)
        finished = true;
        BasicBlock * BB = resumePart.back();
        for (auto it = succ_begin(BB), et = succ_end(BB); it != et; it++)
        {
          if (!contains(resumePart, *it))
          {
            finished = false;
            resumePart.push_back(*it);
          }
        }
      }
      //We actually do the main computation
      for (std::pair<BasicBlock*, std::vector<Instruction*>> pair : controlInstructions)
      {
        for (Instruction * I : pair.second)
        {
          bool isCommon = false;
          for (BasicBlock * BB : resumePart)
          {
            for (Instruction & In : *BB)
            {
              for (Value * op : In.operands())
              {
                if (op == I)
                {
                  isCommon = true;
                  break;
                }
              }
              if (isCommon) break;
            }
            if (isCommon) break;
          }
          if (isCommon && !contains(res, I))
            res.push_back(I);
        }
      }
      return res;
    }

    void replaceUsesOutsideCoro(Value * v, GlobalVariable * gv, std::vector<BasicBlock*>& coroutineBlocks, Function * f)
    {//Replaces the uses of v by gv in blocks of f that are not in coroutineBlocks
      for (BasicBlock & BB : *f)
      {
        if (contains(coroutineBlocks, &BB))
          continue;
        for (Instruction & I : BB)
        {
          if (PHINode * pn = dyn_cast<PHINode>(&I))
          {
            for (int i = 0; i < pn->getNumIncomingValues(); i++)
            {
              if (contains(coroutineBlocks, pn->getIncomingBlock(i)))
                break;//the phinode is in the diamond's end, it'll be removed so it's useless to replace its uses
              if (pn->getIncomingValue(i) == v)
              {
                //We first check if a load of gv is already defined to avoid adding useless ones
                Value * alreadyDefinedLoad = NULL;
                for (Instruction & I : *(pn->getIncomingBlock(i)))
                {
                  if (LoadInst * li = dyn_cast<LoadInst>(&I))
                  {
                    if (li->getOperand(0) == gv)
                      alreadyDefinedLoad = li;
                  }
                }
                //Then we replace the use and add a load if necessary
                if (alreadyDefinedLoad)
                  pn->setIncomingValue(i, alreadyDefinedLoad);
                else
                {
                  LoadInst * loadGvar = new LoadInst(v->getType(), gv, "", pn->getIncomingBlock(i));
                  loadGvar->moveBefore(pn->getIncomingBlock(i)->getFirstNonPHI());
                  pn->setIncomingValue(i, loadGvar);
                }
              }
            }
          }
          else
          {//Here it's a value defined in the coroutine blocks and used outside (most likely defined in the entry)
            int opN = 0;
            for (Value * op : I.operands())
            {
              if (op == v)
              {
                //We check if a load is already defined
                LoadInst * alreadyDefinedLoad = NULL;
                for (Instruction & i : BB)
                {
                  if (LoadInst * li = dyn_cast<LoadInst>(&i))
                  {
                    if (li->getOperand(0) == gv)
                      alreadyDefinedLoad = li;
                  }
                }
                //We add a load if necessary and replace the use
                if (!alreadyDefinedLoad)
                {
                  alreadyDefinedLoad = new LoadInst(v->getType(), gv, "", &I);
                  alreadyDefinedLoad->moveBefore(BB.getFirstNonPHI());
                }

                I.setOperand(opN, alreadyDefinedLoad);
              }
              opN++;
            }
          }
        }
      }
    }

    std::vector<Instruction*> coroutineInstructions(std::vector<BasicBlock*>& coroutineBlocks)
    {//Computes a vector of all the instructions in coroutineBlocks
      std::vector<Instruction*> res;
      for (BasicBlock * BB : coroutineBlocks)
        for (Instruction & I : *BB)
          res.push_back(&I);
      return res;
    }

    void replaceAllUses(std::vector<BasicBlock*>& blocks, ValueToValueMapTy& mapping)
    {//Replaces all uses inside blocks of values defined in mapping by their corresponding mapped value
      for (BasicBlock * BB : blocks)
      {
        for (Instruction & I : *BB)
        { 
          if (I.isUsedByMetadata())
          {//We replace metadata uses
            
            SmallVector<DbgVariableIntrinsic *> DbgUsers;
            findDbgUsers(DbgUsers, &I);
            for (auto *DVI : DbgUsers) 
            {
              if (contains(blocks, DVI->getParent()))
                DVI->replaceVariableLocationOp(&I, mapping[&I]);
              
            }
          }

          if (PHINode * pn = dyn_cast<PHINode>(&I))
          {//Then we must both replace used values and blocks, but blocks are not counted as operands
          //so we have to treat it differently from other instructions
            for (int i = 0; i < pn->getNumIncomingValues(); i++)
            {
              if (mapping.count(pn->getIncomingValue(i)))
                pn->setIncomingValue(i, mapping[pn->getIncomingValue(i)]);
              if (mapping.count(pn->getIncomingBlock(i)))
                pn->setIncomingBlock(i, cast<BasicBlock>(mapping[pn->getIncomingBlock(i)]));
            }
          }
          else
          {
            int i = 0;
            for (Value * op : I.operands())
            {
              if (mapping.count(op))
                I.setOperand(i, mapping[op]);
              i++;
            }
          }
        }
      }
    }

    Value *getWrittenMemoryPointer(Instruction *instruction)
    {
      if (StoreInst *store = dyn_cast<StoreInst>(instruction))
        return store->getPointerOperand();
      if (MemSetInst *memset = dyn_cast<MemSetInst>(instruction))
        return memset->getDest();

      return nullptr;
    }

    Instruction * earliestPositionPossible(Instruction * I, Loop * L)
    {//Finds the earliest position where we can execute I in a loop iteration of L
    //without altering the execution of the application
      if (dyn_cast<PHINode>(I))
      {//Then we cannot move it sooner, but to avoid issues where we add instructions between
      //phi nodes, we put it after the last phiNode
        PHINode * lastPHI = NULL;
        for (PHINode & pn : I->getParent()->phis())
        {
          lastPHI = &pn;
        }
        return lastPHI;
      }
      Instruction * soonest = NULL;
      for (Value * op : I->operands())
      {//We must be after the ealiest position possible of all our operands
        if (Instruction * i = dyn_cast<Instruction>(op))
        {
          i = earliestPositionPossible(i, L);
          if (!soonest || isBefore(i, soonest, L))
            soonest = i;
        }
      }
      if (LoadInst * li = dyn_cast<LoadInst>(I))
      {//Then we must also be after all the memory writing instructions that write in the loaded address
        for (BasicBlock * BB : L->getBlocks())
        {
          for (Instruction & i : *BB)
          {
            if (!isBefore(&i, I, L)) continue;
            if (Value *writtenPointer = getWrittenMemoryPointer(&i))
            {
              if (writtenPointer == li->getPointerOperand() && (!soonest || !isBefore(&i, soonest, L)))
              {
                soonest = &i;
              }
            }
          }
        }
      }
      if (!soonest)
        return I;
      return soonest;
    }

    Instruction * earliestPositionPossible(std::vector<Instruction*>& indVarValInLastIt, Loop * L)
    {//Earliest position possible for all instructions of indVarValInLastIt
      Instruction * earliest = NULL;
      for (Instruction * I : indVarValInLastIt)
      {
        Instruction * candidate = earliestPositionPossible(I, L);
        if (!earliest || !isBefore(candidate, earliest, L))
          earliest = candidate;
      }
      return earliest;
    }

    void moveInstAsEarlyAsPossible(Instruction * I, Loop * L)
    {//Actually performs the moves, but the function is overall the same as earliestPositionPossible
      if (dyn_cast<PHINode>(I))
      {
        I->moveBefore(I->getParent()->getFirstNonPHI());
        return;
      }

      Instruction * soonest = NULL;
      for (Value * op : I->operands())
      {
        if (Instruction * i = dyn_cast<Instruction>(op))
        {
          if (!L->contains(i->getParent()))
            continue;
          moveInstAsEarlyAsPossible(i, L);
          if (!soonest || !isBefore(i, soonest, L))
          {
            soonest = i;
          }
        }
      }
      if (LoadInst * li = dyn_cast<LoadInst>(I))
      {
        for (BasicBlock * BB : L->getBlocks())
        {
          for (Instruction & i : *BB)
          {
            if (!isBefore(&i, I, L)) continue;
            if (Value *writtenPointer = getWrittenMemoryPointer(&i))
            {
              if (writtenPointer == li->getPointerOperand())
              {
                if (!soonest || !isBefore(&i, soonest, L))
                  soonest = &i;
              }
            }
          }
        }
      }
      if (soonest)
      {
        if (dyn_cast<PHINode>(soonest))
        {
          I->moveBefore(soonest->getParent()->getFirstNonPHI());
        }
        else
        {
          I->moveAfter(soonest);
        }
      }
      else
      {
        I->moveBefore(I->getParent()->getFirstNonPHI());
      }
    }

    void moveInstAsEarlyAsPossible(std::vector<Instruction*>& indVarValInLastIt, Loop * L)
    {//Actually performs the moves, but the function is overall the same as earliestPositionPossible
      for (Instruction * I : indVarValInLastIt)
        moveInstAsEarlyAsPossible(I, L);
    }

    bool moveBeforePHINode(Instruction * I, PHINode* P, Loop * L)
    { //Takes I which is defined based on a phi node, reorder it in the phi node's preds
      //and recursively continue until there is no conflicting store or loop
      //Returns whether it could or not
      if (isBefore(I, P, L))
        return true; //This means that I has already been moved
      if (LoadInst * LI = dyn_cast<LoadInst>(I))
      {
        std::vector<BasicBlock*> toIterate = {P->getParent()};
        std::vector<BasicBlock*> seen = toIterate;
        //We iterate over the BB between P and I to check if there is a conflicting store
        while (!toIterate.empty())
        {
          BasicBlock * BB = toIterate.back();
          toIterate.pop_back();
          if (BB != I->getParent())
          {
            for (auto it = succ_begin(BB), et = succ_end(BB); it != et; it++)
            {
              if (!contains(seen, *it))
              {
                seen.push_back(*it);
                toIterate.push_back(*it);
              }
            }
          }
          for (Instruction & i : *BB)
          {
            if (StoreInst * S = dyn_cast<StoreInst>(&i)) {
              if (S->getOperand(1) == LI->getOperand(0))
                return false; // We cannot move I before the PHINode P
            }
            else if (MemSetInst * MI = dyn_cast<MemSetInst>(&i)) {
              if (MI->getArgOperand(0) == LI->getOperand(0))
                return false;
            }
          }
        }
      }
      bool hasPasOperand = false;
      int opN = 0;
      int opNumP = 0;
      for (Value * op : I->operands())
      {//We move the operands before the phiNode
        opN++;
        if (P == op)
        {
          opNumP = opN-1;
          hasPasOperand = true;
          continue;
        }
        if (Instruction * opI = dyn_cast<Instruction>(op))
        {
          if (!moveBeforePHINode(opI, P, L))
            return false;
        }
      }
      if (hasPasOperand)
      {//Then it cannot be moved before P so we have to duplicate it in all
      //incoming blocks of P and replace the use of P with uses of the correspong incomingValue
        PHINode * pn = PHINode::Create(I->getType(), P->getNumIncomingValues(), "", P);
        I->replaceAllUsesWith(pn);
        for (int i = 0; i < P->getNumIncomingValues(); i++)
        {
          if (i == 0)
          {
            I->moveBefore(P->getIncomingBlock(i)->getTerminator());
            I->setOperand(opNumP, P->getIncomingValue(i));
            pn->addIncoming(I, P->getIncomingBlock(i));
          }
          else
          {
            Instruction * IC = I->clone();
            IC->insertBefore(P->getIncomingBlock(i)->getTerminator());
            IC->setOperand(opNumP, P->getIncomingValue(i));
            pn->addIncoming(IC, P->getIncomingBlock(i));
          }
        }
      }
      else
      {//Then we duplicate I in all incomingBlocks of P and create a phiNode to
      //take the right value of I (right copy)
        PHINode * pn = PHINode::Create(I->getType(), P->getNumIncomingValues(), "", P);
        I->replaceAllUsesWith(pn);
        for (int i = 0; i < P->getNumIncomingValues(); i++)
        {
          if (i == 0)
          {
            I->moveBefore(P->getIncomingBlock(i)->getTerminator());
            pn->addIncoming(I, P->getIncomingBlock(i));
          }
          else
          {
            Instruction * IC = I->clone();
            IC->insertBefore(P->getIncomingBlock(i)->getTerminator());
            pn->addIncoming(IC, P->getIncomingBlock(i));
          }
        }
      }
      return true;
    }

    void sortTargets(std::vector<Instruction*>& otherTargets, std::vector<Instruction*>& coroutineLess, std::vector<Instruction*>& withCoroutine, std::vector<Value*>& defInLoop, Function * f, Loop * L)
    {//Sorts the targets depending on whether they require to build a coroutine of not
      DominatorTree DT = DominatorTree(*f);
      logger->debug("      Sorting all otherTargets");
      for (Instruction* target : otherTargets)
      {
        std::string instStr;
        llvm::raw_string_ostream rso(instStr);
        target->print(rso);
        logger->debug("        Sorting target: {}", rso.str());
        std::vector<BasicBlock *> coroutineBlocks = {target->getParent()};
        BasicBlock * diamEntry = target->getParent();
        std::vector<Instruction*> dependencies;
        backwardDFS(target, defInLoop, dependencies, L, target, true);

        //This works only if there is no "if" defining the dependencies
        //When the if in the same loop iteration and before the target,
        //I did something but couldn't test yet it by lack of example
        std::vector<PHINode*> phiNodes = findPhiNodes(dependencies);
                
        bool dependsOnAIf = false;
        std::vector<Instruction*> indVarValInPrevIt;
        std::vector<Loop*> subLoops = L->getSubLoops();
        for (PHINode * pn : phiNodes)
        {
          if (!dependsOnAIf && pn->getParent() != L->getHeader() && !contains(subLoops, pn->getParent()))
            dependsOnAIf = true;
          if (pn->getParent() != L->getHeader()) 
            continue;
          for (int i = 0; i < pn->getNumIncomingValues(); i++)
          {
            if (L->contains(pn->getIncomingBlock(i)))
              if (Instruction * I = dyn_cast<Instruction>(pn->getIncomingValue(i)))
                if (contains(defInLoop, I) && !contains(indVarValInPrevIt, I))
                  indVarValInPrevIt.push_back(I);
          }
        }
        
        if (indVarValInPrevIt.empty()) {
          logger->debug("        \033[31mTarget is constant and should not be in this function\033[0m");
          continue;//In this case, the target is in fact constant so shouldn't be there
          //But in case, we still put that verification
        }

        if (!dependsOnAIf)
        {
          logger->debug("        Target added to coroutineLess");
          coroutineLess.push_back(target);
        }
        else
        {
          //TODO: test this part (I have no example)
          PHINode * lastPHINode = NULL;
          for (PHINode * pn : phiNodes)
          {
            if (pn->getParent() != L->getHeader() && !contains(subLoops, pn->getParent()))
            {
              if (!lastPHINode || isBefore(lastPHINode, pn, L))
              {
                lastPHINode = pn;
              }
            }
          }
          if (moveBeforePHINode(target, lastPHINode, L))
          {//We only add those that can be turned into a coroutine,
          //others require duplicating the whole diamond and it can be costly
            logger->debug("        Target added to withCoroutine");
            withCoroutine.push_back(target);
          } else {
            logger->debug("        Target too costly to be turned into a coroutine, skipping");
          }
        }
      }
    }

    bool prefetchOtherTargets(std::vector<Instruction*>& otherTargets, std::map<BasicBlock*, struct diamondInfo>& diamMap, std::vector<Value*>& defInLoop, Function * f, Loop * L)
    {//Prefetches the targets that are always executed and thus do not need a coroutine
      bool modified = false;
      DominatorTree DT = DominatorTree(*f);
      for (Instruction* target : otherTargets)
      {
        std::string instStr;
        llvm::raw_string_ostream rso(instStr);
        target->print(rso);
        logger->debug("        Handling target: {}", rso.str());
        std::vector<BasicBlock *> coroutineBlocks = {target->getParent()};
        BasicBlock * diamEntry = target->getParent();
        std::vector<Instruction*> dependencies;
        logger->debug("          Performing backward DFS to find dependencies of the target");
        backwardDFS(target, defInLoop, dependencies, L, target, true);

        //This works only if there is no "if" defining the dependencies
        //When the if in the same loop iteration and before the target,
        //I did something but couldn't test yet it by lack of example
        logger->debug("          Searching for PhiNodes among dependencies");
        std::vector<PHINode*> phiNodes = findPhiNodes(dependencies);
                
        std::vector<Instruction*> indVarValInPrevIt;
        for (PHINode * pn : phiNodes)
        {
          if (pn->getParent() != L->getHeader())
            continue;
          for (int i = 0; i < pn->getNumIncomingValues(); i++)
          {
            if (L->contains(pn->getIncomingBlock(i)))
              if (Instruction * I = dyn_cast<Instruction>(pn->getIncomingValue(i)))
                if (contains(defInLoop, I) && !contains(indVarValInPrevIt, I))
                  indVarValInPrevIt.push_back(I);
          }
        }
        
        if (indVarValInPrevIt.empty()) {
          logger->debug("          \033[31mTarget is constant and should not be in this function\033[0m");
          continue;//In this case, the target is in fact constant so shouldn't be there
          //But in case, we still put that verification
        }
       
        logger->debug("          Finding earliest position possible for the target insertion");
        Instruction * hypotheticalInsertPos = earliestPositionPossible(indVarValInPrevIt, L);
        // if (!isBefore(hypotheticalInsertPos, target, L))
        // {
        //   std::vector<BasicBlock*> seenForMax;
        //   int maxInstDuringPrefetch = maxNumberOfInstructionsBetween(hypotheticalInsertPos, target, seenForMax, L) - dependencies.size() + 1;//we remove the dependencies because they'll be moved earlier
        //   if (maxInstDuringPrefetch < 10)
        //     continue;
        // }
        logger->debug("          Finding last dependency in previous iteration");
        Instruction * lastDepInPrevIteration = NULL;
        for (PHINode * pn : phiNodes)
        {
          if (pn->getParent() != L->getHeader())
            continue;
          for (int i = 0; i < pn->getNumIncomingValues(); i++)
          {
            if (L->contains(pn->getIncomingBlock(i)))
              if (Instruction * I = dyn_cast<Instruction>(pn->getIncomingValue(i)))
                if (contains(defInLoop, I) && (!lastDepInPrevIteration || isBefore(lastDepInPrevIteration, I, L)))
                  lastDepInPrevIteration = I;
          }
        }
        
        logger->debug("          Moving instructions as early as possible");
        std::map<Value*, Value*> ValMap;
        moveInstAsEarlyAsPossible(indVarValInPrevIt, L);
        Instruction * last = NULL;
        for (PHINode * pn : phiNodes)
        {
          if (pn->getParent() != L->getHeader())
            continue;
          for (int i = 0; i < pn->getNumIncomingValues(); i++)
          {
            if (L->contains(pn->getIncomingBlock(i)))
              if (Instruction * I = dyn_cast<Instruction>(pn->getIncomingValue(i)))
                if (contains(defInLoop, I) && (!last || isBefore(last, I, L)))
                  last = I;
          }
        }
        std::vector<Instruction*> clonedInst;
        //We copy the computation of the next address as soon as possible and prefetch it
        logger->debug("          Cloning dependencies of prefetch instruction");
        for (int i = 0; i < dependencies.size()-1; i++)
        {//We ignore the last one because it's the target, we replace it by the prefetch
          Value * v = dependencies[i];
          if (Instruction * I = dyn_cast<Instruction>(v))
          {
            if (PHINode * pn = dyn_cast<PHINode>(v))
            {
              ValMap[pn] = pn->getIncomingValueForBlock(L->getLoopLatch());
              continue;
            }
            Instruction * IC = I->clone();
            clonedInst.push_back(IC);
            ValMap[I] = IC;
            IC->insertAfter(last);
            int opN = 0;
            for (Value * op : IC->operands())
            {
              if (ValMap.contains(op))
                IC->setOperand(opN, ValMap[op]);
              opN++;
            }
            last = IC;
          }
        }
        
        modified = true;
        //logger->debug("        Inserting prefetch instruction with dependencies");
        Type *I32 = Type::getInt32Ty(f->getParent()->getContext());
        // Use the address type itself (T*), not pointer-to-pointer (T**), for the prefetch overload
        // This matches the coroutine path and avoids signature mismatches
        Function * PrefetchFunc = Intrinsic::getDeclaration(f->getParent(), Intrinsic::prefetch, target->getOperand(0)->getType());

        // Resolve prefetch address using enhanced helper function
        Value *prefetchAddr = resolvePrefetchAddress(dependencies, ValMap, L, target);
        if (!prefetchAddr) {
          logger->debug("          \033[33mNo suitable prefetch address found, skipping prefetch\033[0m");
          continue;
        }

        Value *rw = ConstantInt::get(I32, 0);
        Value *locality = ConstantInt::get(I32, 0);
        Value *cacheType = ConstantInt::get(I32, 1);

        // Create prefetch instruction first
        CallInst * prefetch = CallInst::Create(PrefetchFunc, {prefetchAddr, rw, locality, cacheType});
        prefetch->insertAfter(last);

        // Log the prefetch details
        std::string prefetchStr;
        llvm::raw_string_ostream pfRso(prefetchStr);
        prefetch->print(pfRso);
        std::string typeStr = typeToString(prefetchAddr->getType());
        logger->debug("          \033[32mInserting prefetch instruction:\033[0m");
        logger->debug("            \033[32mTarget:  {}\033[0m", rso.str());
        logger->debug("            \033[32mPf inst: {}\033[0m", pfRso.str());
        logger->debug("            \033[32mPf type: {}\033[0m", typeStr);
        directPrefetchInsertions++;

        // Now ensure prefetchAddr has correct pointer type for the intrinsic
        Type *expectedPtrTy = target->getOperand(0)->getType();
        if (!prefetchAddr->getType()->isPointerTy()) {
            logger->debug("          \033[33mPrefetchAddr is not a pointer type ({}), inserting inttoptr\033[0m",
                 typeStr);
            // Insert inttoptr right before the prefetch instruction to ensure dominance
            IntToPtrInst *inttoptr = new IntToPtrInst(prefetchAddr, expectedPtrTy, "", prefetch);
            prefetch->setOperand(0, inttoptr); // Update the prefetch operand
        } else if (prefetchAddr->getType() != expectedPtrTy) {
            std::string expectedTypeStr = typeToString(expectedPtrTy);
            logger->debug("          \033[33mPrefetchAddr type mismatch ({} vs {}), inserting bitcast\033[0m",
                 typeStr, expectedTypeStr);
            // Insert bitcast right before the prefetch instruction to ensure dominance
            BitCastInst *bitcast = new BitCastInst(prefetchAddr, expectedPtrTy, "", prefetch);
            prefetch->setOperand(0, bitcast); // Update the prefetch operand
        }
        BasicBlock * resumingBlock = prefetch->getParent();
        BasicBlock * originalBlock = prefetch->getParent();
        BasicBlock * prefetchingBlock = NULL;
        for (Instruction * IC : clonedInst)
        {
          if (LoadInst * li = dyn_cast<LoadInst>(IC))
          {
            if (!prefetchingBlock)
            {
              Instruction * first = getFirstInst(clonedInst, L);
              prefetchingBlock = prefetch->getParent()->splitBasicBlock(first);
              resumingBlock = prefetchingBlock->splitBasicBlock(prefetch);
              prefetch->moveBefore(prefetchingBlock->getTerminator());
            }
            BasicBlock * verifBlc = li->getParent();
            prefetchingBlock = verifBlc->splitBasicBlock(li);
            IRBuilder<> verifBuilder(verifBlc->getTerminator());
            Value * cmp = verifBuilder.CreateICmpNE(li->getOperand(0),Constant::getNullValue(li->getOperand(0)->getType()));
            if (GetElementPtrInst * gep = dyn_cast<GetElementPtrInst>(li->getOperand(0)))
            {
              Value * cmp2 = verifBuilder.CreateICmpNE(gep->getOperand(0),Constant::getNullValue(gep->getOperand(0)->getType()));
              cmp = verifBuilder.CreateAnd(cmp, cmp2);
            }
            BranchInst * newTerm = BranchInst::Create(prefetchingBlock, resumingBlock, cmp);
            ReplaceInstWithInst(verifBlc->getTerminator(), newTerm);
            transferPHIIncomingForNewPredecessor(
              resumingBlock,
              prefetchingBlock,
              verifBlc,
              "after direct prefetch branch rewrite");
            pruneInvalidIncomingForPHIs(prefetchingBlock, "after direct prefetch branch rewrite");
            pruneInvalidIncomingForPHIs(resumingBlock, "after direct prefetch branch rewrite");

            validatePHINodes(originalBlock, "after direct prefetch block split");
            validatePHINodes(verifBlc, "after direct prefetch block split");
            validatePHINodes(prefetchingBlock, "after direct prefetch block split");
            validatePHINodes(resumingBlock, "after direct prefetch block split");
            verifyFunctionAfterRewrite(f, "after direct prefetch block split");
          }
        }
        logger->debug("          Prefetch instruction successfully inserted for target");
      }
      return modified;
    }

    void moveInstBefore(Instruction * I, Instruction * before, std::vector<Instruction*> memoryWritingInst)
    {//Moves I before "before", recursively moving its dependencies
      if (I->getParent() == before->getParent()) return;
      I->moveBefore(before);
      for (Value * op : I->operands())
      {//We move the operands
        if (Instruction * opI = dyn_cast<Instruction>(op))
          moveInstBefore(opI, I, memoryWritingInst);
        for (Instruction * i : memoryWritingInst)
        {//We move the instructions that write in the operand
          if (dyn_cast<StoreInst>(i) && i->getOperand(1) == op)
          {
            if (Instruction * opI = dyn_cast<Instruction>(op))
              moveInstBefore(i, opI, memoryWritingInst);
            else
              moveInstBefore(i, I, memoryWritingInst);
          }
          else if (MemSetInst * MI = dyn_cast<MemSetInst>(i))
          {
            if (MI->getArgOperand(0) == op)
            {
              if (Instruction * opI = dyn_cast<Instruction>(op))
                moveInstBefore(i, opI, memoryWritingInst);
              else
                moveInstBefore(i, I, memoryWritingInst);
            }
          }
          //There are probably more to take into account... but I didn't find a way to access the written memory
          //independently from checking all known instructions that can write and treat them separatly
        }
      }
    }

    void moveOtherInstInResume(std::map<BasicBlock*, std::vector<Instruction*>>& otherInstructions, BasicBlock* resumingBlc, Instruction* stateSet0, Instruction* stateSet1, Instruction * prefetch, DominatorTree& DT)
    {//Moves the instructions that are not required to know if the target will be executed or not in the resuming part of the coroutine
    //This way we maximize the number of instructions during the prefetch to maximize the chances of timeliness and we avoid having execution alterations because
    //the non moved instructions are executed sooner than in the original code
      std::vector<Instruction*> toMove;
      BasicBlock* prefetchingBlc = prefetch->getParent();
      for (std::pair<BasicBlock*, std::vector<Instruction*>> pair : otherInstructions)
      {
        if (DT.dominates(pair.first, prefetchingBlc) || pair.first == prefetchingBlc)
        {
          for (Instruction * I : pair.second) //FixGi
          {
            if (dyn_cast<PHINode>(I)) {
                PHINode *phi = dyn_cast<PHINode>(I);
                bool allLoadsMatch = true;
                LoadInst *firstLoad = nullptr;

                // Iterate over all pairs of incoming values
                for (unsigned i = 0; i < phi->getNumIncomingValues(); ++i) {
                    LoadInst *load = dyn_cast<LoadInst>(phi->getIncomingValue(i));
                    if (!load) {
                        allLoadsMatch = false;
                        break;
                    }
                    if (!firstLoad) {
                        firstLoad = load;  // Set the first load
                    } else {
                        // Check if the current load matches the first load
                        if (firstLoad->getOperand(0) != load->getOperand(0) ||
                            firstLoad->getAlign() != load->getAlign() ||
                            firstLoad->isVolatile() != load->isVolatile()) {
                            allLoadsMatch = false;
                            break;
                        }
                    }
                }

                if (allLoadsMatch && firstLoad) {
                    // Replace all uses of the phi node with the first load
                    phi->replaceAllUsesWith(firstLoad);

                    // Remove all other loads if they're only used by this phi
                    for (unsigned i = 0; i < phi->getNumIncomingValues(); ++i) {
                        LoadInst *load = dyn_cast<LoadInst>(phi->getIncomingValue(i));
                        if (load != firstLoad && load->hasOneUse()) {
                            load->eraseFromParent();
                        }
                    }

                    // Finally, remove the phi node
                    phi->eraseFromParent();
                    toMove.push_back(firstLoad);
                    continue;
                }
            }

             if (I->isUsedByMetadata())
            {//We replace metadata uses
              
              SmallVector<DbgVariableIntrinsic *> DbgUsers;
              findDbgUsers(DbgUsers, I);
              for (auto *DVI : DbgUsers) 
              {
                  toMove.push_back(DVI);
                
              }
            }

            if (I != prefetch && I != stateSet1 && I != stateSet0 && !(dyn_cast<BranchInst>(I)) && !contains(toMove, I))
            {
              toMove.push_back(I);
            }
          }
        }
      }
      for (int i = toMove.size()-1; i >= 0; i--)
      {//we insert starting from the last so that they are in the same order in the resuming
      //block as they were in the initial computation
        toMove[i]->moveBefore(resumingBlc->getFirstNonPHI());
      }
    }

    void moveCommonInstInEntry(std::vector<BasicBlock*>& newBlocks, std::vector<Instruction*>& commonInstructions, BasicBlock* BBentry)
    {//Moves the instructions required both in the resuming part and control part in the entry so that the values are defined for both
    //(creates overhead because it duplicates their execution)
      std::vector<Instruction*> memoryWritingInst;
      for (BasicBlock * BB : newBlocks)
      {
        for (Instruction & I : *BB)
        {
          if (I.mayWriteToMemory())
            if (!contains(memoryWritingInst, &I))
              memoryWritingInst.push_back(&I);
        }
      }

      for (Instruction* I : commonInstructions)
        moveInstBefore(I, BBentry->getTerminator(), memoryWritingInst);
    }

    void moveWritingInstInResume(BasicBlock * diamEntry, BasicBlock* resumingBlc, ValueToValueMapTy& VMap, Loop * L)
    {//Moves the instructions that write in memory in the resuming part to avoid altering the execution
      for (Instruction & I : *diamEntry)
      {
        Value * storedTo = NULL;
        if (StoreInst * s = dyn_cast<StoreInst>(&I))
          storedTo = s->getOperand(1);
        else if (MemSetInst * m = dyn_cast<MemSetInst>(&I))
          storedTo = m->getArgOperand(0);

        if (!storedTo) continue;

        if (VMap[diamEntry] != VMap[I.getParent()])
        {
          dbgs() << I << "\n" << "this shouldn't happen, this coroutine cannot be created\n";
        }

        bool hasAUseBefore = false;
        for (User * U : storedTo->users())
        {
          if (Instruction * UI = dyn_cast<Instruction>(U))
          {
            if (isBefore(UI, &I, L))
            {
              hasAUseBefore = true;
              break;
            }
          }
        }
        //if it has a use before we must move it to the resuming block
        if (hasAUseBefore)
          cast<Instruction>(VMap[&I])->moveBefore(resumingBlc->getFirstNonPHI());
      }
    }

    void addReturnStores(std::vector<GlobalVariable*>& returnVars, std::map<GlobalVariable*, Instruction*>& GVarMap, std::vector<BasicBlock*>& coroutineBlocks, ValueToValueMapTy& VMap, BasicBlock * BBentry, BasicBlock * BBexit)
    {//Adds stores to the return variables
      for (GlobalVariable* retVar : returnVars)
      {
        if (!contains(coroutineBlocks, GVarMap[retVar]))
        {//return variable corresponds to a PHINode using values computed in the diamond turned into a coroutine
          if (PHINode * pn = dyn_cast<PHINode>(GVarMap[retVar]))
          {
            std::vector<Value*> seenIncomingVal;
            for (int i = 0; i < pn->getNumIncomingValues(); i++)
            {
              Value * op = pn->getIncomingValue(i);
              if (contains(seenIncomingVal, op)) continue;
                seenIncomingVal.push_back(op);
              if (!VMap.count(op))
              {
                if (Instruction * opI = dyn_cast<Instruction>(op))
                  dbgs() << *opI << " should be arg of a coroutine\n";
                else//it's a constant or a global variable
                  StoreInst * store = new StoreInst(op, retVar, (cast<BasicBlock>(VMap[pn->getIncomingBlock(i)]))->getTerminator());
              }
              else if (dyn_cast<Instruction>(op))
                StoreInst * store = new StoreInst(VMap[op], retVar, (cast<BasicBlock>(VMap[pn->getIncomingBlock(i)]))->getTerminator());
              else//it's a constant or a global variable
                StoreInst * store = new StoreInst(op, retVar, (cast<BasicBlock>(VMap[pn->getIncomingBlock(i)]))->getTerminator());
            }
          }
        }
        else if (!(cast<Instruction>(VMap[GVarMap[retVar]])->getParent() == BBentry))
        {//This shouldn't happen because it means the instruction used outside the diamond isn't dominating its uses
          StoreInst * store = new StoreInst(VMap[GVarMap[retVar]], retVar, (cast<Instruction>(VMap[GVarMap[retVar]]))->getParent()->getTerminator());
        }
        else
        {//Otherwise it must be in the entry of the diamond because it's used after it and an instruction must dominate its uses
          StoreInst * store = new StoreInst(VMap[GVarMap[retVar]], retVar, BBexit->getTerminator());
        }
      }
    }

    bool isACoroCall(std::vector<CallInst*> calls, Instruction * I)
    {//checks if I is a call to a coroutine
      for (CallInst * C : calls)
        if (C == I)
          return true;
      return false;
    }

    bool validatePHINodes(BasicBlock* BB, const std::string& context)
    {//Validates that each PHINode has the exact incoming mapping expected from the block's predecessors
      if (BB->phis().empty())
        return true;

      bool isValid = true;
      std::map<BasicBlock*, unsigned> expectedIncomingCounts;
      for (pred_iterator PI = pred_begin(BB), PE = pred_end(BB); PI != PE; ++PI)
        expectedIncomingCounts[*PI]++;

      for (PHINode& phi : BB->phis())
      {
        std::map<BasicBlock*, unsigned> actualIncomingCounts;
        for (unsigned i = 0; i < phi.getNumIncomingValues(); ++i)
          actualIncomingCounts[phi.getIncomingBlock(i)]++;

        for (const auto& entry : expectedIncomingCounts)
        {
          BasicBlock* pred = entry.first;
          unsigned expectedCount = entry.second;
          unsigned actualCount = actualIncomingCounts[pred];
          if (actualCount != expectedCount)
          {
            logger->error(
              "PHINode validation failed in {}: predecessor '{}' expected {} incoming value(s) but PHINode has {}",
              context,
              pred ? pred->getName().str() : std::string("<null>"),
              expectedCount,
              actualCount);
            isValid = false;
          }
        }

        for (const auto& entry : actualIncomingCounts)
        {
          BasicBlock* incomingBlock = entry.first;
          unsigned actualCount = entry.second;
          unsigned expectedCount = expectedIncomingCounts[incomingBlock];
          if (expectedCount != actualCount)
          {
            logger->error(
              "PHINode validation found unexpected incoming mapping in {}: block '{}' contributes {} incoming value(s) but {} predecessor edge(s) exist",
              context,
              incomingBlock ? incomingBlock->getName().str() : std::string("<null>"),
              actualCount,
              expectedCount);
            isValid = false;
          }
        }
      }

      return isValid;
    }

    bool validateFunctionPHINodes(Function* f, const std::string& context)
    {//Validates all PHINodes in a function
      bool isValid = true;
      
      // Only log start message
      logger->debug("Starting PHINode validation for function '{}' (context: {})", f->getName().str(), context);
      
      // Perform validation
      for (BasicBlock& BB : *f)
      {
        std::string blockContext = context + " in block " + BB.getName().str();
        if (!validatePHINodes(&BB, blockContext))
        {
          isValid = false;
        }
      }
      
      // Log final result
      if (isValid)
      {
        logger->debug("PHINode validation SUCCEEDED for function '{}'", f->getName().str());
      }
      else
      {
        logger->error("PHINode validation FAILED for function '{}'", f->getName().str());
        logger->error("Re-run with -dump-detailed-phi-failures to emit detailed PHI state diagnostics for this failure.");
      }
      
      return isValid;
    }

    bool verifyFunctionAfterRewrite(Function* f, const std::string& context)
    {//Runs LLVM's verifier at a specific rewrite phase and logs failures without changing pass behavior yet
      std::string verifierOutput;
      raw_string_ostream verifierStream(verifierOutput);
      bool broken = verifyFunction(*f, &verifierStream);
      verifierStream.flush();

      if (broken)
      {
        logger->error("verifyFunction FAILED for function '{}' (context: {})", f->getName().str(), context);
        if (!verifierOutput.empty())
          logger->error("verifyFunction details: {}", verifierOutput);
        return false;
      }

      logger->debug("verifyFunction SUCCEEDED for function '{}' (context: {})", f->getName().str(), context);
      return true;
    }

    bool hasExternalSuccessorReferences(Function *f)
    {
      for (BasicBlock &BB : *f)
      {
        Instruction *terminator = BB.getTerminator();
        if (!terminator)
          continue;

        for (Value *operand : terminator->operands())
        {
          if (BasicBlock *successor = dyn_cast<BasicBlock>(operand))
          {
            if (successor->getParent() != f)
              return true;
          }
        }
      }

      return false;
    }

    bool transferPHIIncomingForNewPredecessor(BasicBlock* block, BasicBlock* sourcePred, BasicBlock* newPred, const std::string& context)
    {//Deterministically transfers PHI incomings from a known source predecessor to a new predecessor
      bool transferredAll = true;
      for (PHINode& phi : block->phis())
      {
        if (phi.getBasicBlockIndex(newPred) >= 0)
          continue;

        int sourceIndex = phi.getBasicBlockIndex(sourcePred);
        if (sourceIndex < 0)
        {
          logger->error(
            "Cannot transfer PHI incoming in {}: source predecessor '{}' is missing for block '{}'",
            context,
            sourcePred ? sourcePred->getName().str() : std::string("<null>"),
            block ? block->getName().str() : std::string("<null>"));
          transferredAll = false;
          continue;
        }

        Value* incomingValue = phi.getIncomingValue(sourceIndex);
        if (Instruction* incomingInst = dyn_cast<Instruction>(incomingValue))
        {
          if (incomingInst->getParent() == sourcePred && sourcePred != newPred)
          {
            logger->error(
              "Cannot transfer PHI incoming in {}: value for predecessor '{}' is defined inside that predecessor and cannot be reused on '{}'",
              context,
              sourcePred ? sourcePred->getName().str() : std::string("<null>"),
              newPred ? newPred->getName().str() : std::string("<null>"));
            transferredAll = false;
            continue;
          }
        }

        phi.addIncoming(incomingValue, newPred);
      }

      pruneInvalidIncomingForPHIs(block, context);
      return transferredAll;
    }

    void finalizeSplitBlockConditionalRewrite(BasicBlock* dispatchBlock, BasicBlock* continueBlock, BasicBlock* exitBlock, const std::string& context)
    {//Prunes and validates the blocks affected by a SplitBlock-based conditional rewrite without inventing PHI values
      pruneInvalidIncomingForPHIs(dispatchBlock, context);
      pruneInvalidIncomingForPHIs(continueBlock, context);
      if (exitBlock)
        pruneInvalidIncomingForPHIs(exitBlock, context);

      validatePHINodes(dispatchBlock, context);
      validatePHINodes(continueBlock, context);
      if (exitBlock)
        validatePHINodes(exitBlock, context);
    }

    void addConditionalExitIncomingForBoolPHIs(BasicBlock* exitBlock, BasicBlock* newPred, bool tookExit, const std::string& context)
    {//Adds the exact boolean guard value for a newly created conditional-exit edge
      if (!exitBlock || !newPred)
        return;

      Constant* incomingGuard = ConstantInt::get(Type::getInt1Ty(exitBlock->getContext()), tookExit ? 1 : 0);
      for (PHINode& phi : exitBlock->phis())
      {
        if (phi.getBasicBlockIndex(newPred) >= 0)
          continue;

        if (!phi.getType()->isIntegerTy(1))
        {
          logger->debug(
            "Not adding conditional-exit incoming in {} for PHI '{}' from predecessor '{}' because it is not i1-typed",
            context,
            phi.getName().str(),
            newPred->getName().str());
          continue;
        }

        bool allExistingIncomingAreConstants = true;
        for (unsigned i = 0; i < phi.getNumIncomingValues(); ++i)
        {
          if (!isa<ConstantInt>(phi.getIncomingValue(i)))
          {
            allExistingIncomingAreConstants = false;
            break;
          }
        }

        if (!allExistingIncomingAreConstants)
        {
          logger->debug(
            "Not adding conditional-exit incoming in {} for PHI '{}' from predecessor '{}' because existing incomings are not all constant i1 values",
            context,
            phi.getName().str(),
            newPred->getName().str());
          continue;
        }

        phi.addIncoming(incomingGuard, newPred);
      }

      pruneInvalidIncomingForPHIs(exitBlock, context);
    }

    struct ConditionalExitIncomingMapping
    {
      BasicBlock* pred;
      Value* value;
    };

    GlobalVariable* getOrCreateInternalReturnGlobal(Module& M, const std::string& name, Type* type)
    {//Creates or reuses an internal global used to forward values out of a coroutine
      M.getOrInsertGlobal(name, type);
      GlobalVariable* global = M.getNamedGlobal(name);
      global->setLinkage(GlobalValue::InternalLinkage);
      global->setInitializer(Constant::getNullValue(type));
      global->setConstant(false);
      return global;
    }

    std::vector<ConditionalExitIncomingMapping> collectConditionalExitIncomingMappings(PHINode& loopExitPhi, ValueToValueMapTy& VMap)
    {//Collects the exact coroutine-side incoming mappings that correspond to loop-exit edges
      std::vector<ConditionalExitIncomingMapping> mappings;
      for (unsigned i = 0; i < loopExitPhi.getNumIncomingValues(); ++i)
      {
        BasicBlock* incomingBlock = loopExitPhi.getIncomingBlock(i);
        if (!VMap.count(incomingBlock))
          continue;

        Value* incomingValue = loopExitPhi.getIncomingValue(i);
        Value* mappedValue = VMap.count(incomingValue) ? cast<Value>(VMap[incomingValue]) : incomingValue;
        mappings.push_back({cast<BasicBlock>(VMap[incomingBlock]), mappedValue});
      }
      return mappings;
    }

    void wireConditionalExitPHIs(
      Module& M,
      Function* sourceFunction,
      BasicBlock* loopExit,
      BasicBlock* conditionalExitBlock,
      BasicBlock*& newLoopExit,
      ValueToValueMapTy& VMap,
      const std::string& coroString,
      int& retCount)
    {//Builds the source/coroutine PHI bridge for conditional exits from explicit predecessor mappings
      BasicBlock* condExitBlc = nullptr;
      for (PHINode& pn : loopExit->phis())
      {
        std::vector<ConditionalExitIncomingMapping> mappings = collectConditionalExitIncomingMappings(pn, VMap);
        if (mappings.empty())
          continue;

        if (!condExitBlc)
        {
          condExitBlc = BasicBlock::Create(sourceFunction->getContext(), "", sourceFunction, loopExit);
          newLoopExit = condExitBlc;
          BranchInst::Create(loopExit, condExitBlc);
        }

        PHINode* coroPN = PHINode::Create(pn.getType(), mappings.size(), "", conditionalExitBlock->getFirstNonPHI());
        for (const ConditionalExitIncomingMapping& mapping : mappings)
          coroPN->addIncoming(mapping.value, mapping.pred);

        GlobalVariable* retPN = getOrCreateInternalReturnGlobal(
          M,
          coroString + ".return-cond-exit-" + std::to_string(retCount),
          pn.getType());
        retCount++;

        new StoreInst(coroPN, retPN, conditionalExitBlock->getFirstNonPHI());
        LoadInst* retLoad = new LoadInst(pn.getType(), retPN, "", condExitBlc->getTerminator());
        pn.addIncoming(retLoad, condExitBlc);
      }

      validatePHINodes(conditionalExitBlock, "after conditional exit PHI updates");
      validatePHINodes(loopExit, "after conditional exit PHI updates");
      if (condExitBlc)
        validatePHINodes(condExitBlc, "after conditional exit PHI updates");
      verifyFunctionAfterRewrite(sourceFunction, "after conditional exit PHI updates");
    }

    // TODO: This should be evaluated whether it is necessary or not
    // Remove incoming edges in PHI nodes that no longer correspond to actual predecessors
    void pruneInvalidIncomingForPHIs(BasicBlock* block, const std::string& context)
    {
      // Collect actual predecessors
      SmallVector<BasicBlock*, 8> preds;
      for (pred_iterator PI = pred_begin(block), PE = pred_end(block); PI != PE; ++PI)
        preds.push_back(*PI);

      for (PHINode& phi : block->phis())
      {
        // Remove any incoming whose block is not an actual predecessor
        for (int i = static_cast<int>(phi.getNumIncomingValues()) - 1; i >= 0; --i)
        {
          BasicBlock* incBB = phi.getIncomingBlock(i);
          bool isPred = false;
          for (BasicBlock* p : preds) { if (p == incBB) { isPred = true; break; } }
          if (!isPred)
          {
            // Log once at debug level to aid diagnosis
            logger->debug("Pruning invalid PHI incoming in {}: removing incoming from '{}'", context, incBB ? incBB->getName().str() : std::string("<null>"));
            phi.removeIncomingValue(i, /*DeletePHIIfEmpty=*/false);
          }
        }
      }
    }

    void addCoroCallsAndCleanSourceCode(Loop* L, Function * f, Function * coro, BasicBlock* diamEntry, std::vector<CallInst*>& coroutineCalls, std::vector<BasicBlock*>& coroutineBlocks, std::vector<Value*>& coroArgs, Instruction* lastArg, GlobalVariable* condLoopExit, BasicBlock* loopExit, LoopInfo &LI, DominatorTree &DT)
    {//Adds the calls to the coroutine in the loop L and removes the target's diamond using SplitBlock

      // PRE-VALIDATION: Check the state of the function before our modifications
      validateFunctionPHINodes(f, "BEFORE addCoroCallsAndCleanSourceCode modifications");

      // PRE-VALIDATION: Also check the coroutine function state
      validateFunctionPHINodes(coro, "BEFORE addCoroCallsAndCleanSourceCode modifications");

      // PHASE 1a: Handle the case where lastArg is not in the loop or doesn't exist
      // Note: Phase 1a and Phase 1b are mutually exclusive - only one executes
      CallInst * coroCall = NULL;
      if (!lastArg || !L->contains(lastArg->getParent()))
      { 
        Instruction* firstNonPhi = L->getHeader()->getFirstNonPHI();

        // Step 1: Insert conditional logic BEFORE splitting to maintain natural flow
        BasicBlock* oldHeader = L->getHeader();

        // Insert our conditional logic in the header before splitting
        // This ensures the conditional logic stays in oldHeader after the split
        LoadInst* loadCondLoopExit = new LoadInst(Type::getInt1Ty(f->getContext()), condLoopExit, "", firstNonPhi);
        coroCall = CallInst::Create(coro, coroArgs, "", loadCondLoopExit);
        coroutineCalls.push_back(coroCall);
        
        // Step 2: Split AFTER our conditional logic is in place
        // SplitBlock will create: oldHeader -> blockPart1 with proper CFG
        BasicBlock* blockPart1 = SplitBlock(oldHeader, loadCondLoopExit->getNextNonDebugInstruction(), &DT, &LI);
        
        // Validate CFG after SplitBlock without inventing PHI incomings.
        finalizeSplitBlockConditionalRewrite(oldHeader, blockPart1, nullptr, "Phase 1a: after SplitBlock");

        // Step 3: Create proper control flow structure
        // SplitBlock only splits the block but doesn't create the control flow we need
        // We need to manually create the conditional branch structure

        // Remove whatever terminator SplitBlock created
        oldHeader->getTerminator()->eraseFromParent();

        // Create the conditional branch: if (loadCondLoopExit) goto loopExit else goto blockPart1
        BranchInst::Create(loopExit, blockPart1, loadCondLoopExit, oldHeader);

        logger->debug("Created conditional branch: if (cond) goto loopExit else goto blockPart1");

        addConditionalExitIncomingForBoolPHIs(loopExit, oldHeader, true, "Phase 1a: final");
        finalizeSplitBlockConditionalRewrite(oldHeader, blockPart1, loopExit, "Phase 1a: final");
        verifyFunctionAfterRewrite(f, "Phase 1a: final");
      }
      else
      {
        // PHASE 1b: Handle the case where lastArg exists and is in the loop
        Instruction* insertionPoint = lastArg->getNextNonDebugInstruction();

        BasicBlock* oldBlock = insertionPoint->getParent();
        // Step 1: Insert conditional logic BEFORE splitting to maintain natural flow
        // This ensures the conditional logic stays in oldBlock after the split

        // Insert our conditional logic in the block before splitting
        LoadInst* loadCondLoopExit = new LoadInst(Type::getInt1Ty(f->getContext()), condLoopExit, "", insertionPoint);
        coroCall = CallInst::Create(coro, coroArgs, "", loadCondLoopExit);
        coroutineCalls.push_back(coroCall);
        
        // Step 2: Split AFTER our conditional logic is in place
        // SplitBlock will create: oldBlock -> blockPart1 with proper CFG
        BasicBlock* blockPart1 = SplitBlock(oldBlock, loadCondLoopExit->getNextNonDebugInstruction(), &DT, &LI);

        // Validate CFG after SplitBlock without inventing PHI incomings.
        finalizeSplitBlockConditionalRewrite(oldBlock, blockPart1, nullptr, "Phase 1b: after SplitBlock");

        // Step 3: Create proper control flow structure
        // SplitBlock only splits the block but doesn't create the control flow we need
        // We need to manually create the conditional branch structure

        // Remove whatever terminator SplitBlock created
        oldBlock->getTerminator()->eraseFromParent();

        // Create the conditional branch: if (loadCondLoopExit) goto loopExit else goto blockPart1
        BranchInst::Create(loopExit, blockPart1, loadCondLoopExit, oldBlock);

        logger->debug("Created conditional branch: if (cond) goto loopExit else goto blockPart1");

        addConditionalExitIncomingForBoolPHIs(loopExit, oldBlock, true, "Phase 1b: final");
        finalizeSplitBlockConditionalRewrite(oldBlock, blockPart1, loopExit, "Phase 1b: final");
        verifyFunctionAfterRewrite(f, "Phase 1b: final");
      }
      logger->debug("Done with initial coroutine call insertion");
      // PHASE 2: Insert coroutine call at diamEntry terminator

      // Step 1: Insert conditional logic BEFORE splitting to maintain natural flow
      // This ensures the conditional logic stays in oldBlock after the split

      // Insert our conditional logic in the block before splitting
      LoadInst* loadCondLoopExit = new LoadInst(Type::getInt1Ty(f->getContext()), condLoopExit, "", diamEntry->getTerminator());
      coroCall = CallInst::Create(coro, coroArgs, "", loadCondLoopExit);
      coroutineCalls.push_back(coroCall);

      BasicBlock* oldBlock = loadCondLoopExit->getParent();

      // Step 2: Split AFTER our conditional logic is in place
      // SplitBlock will create: oldBlock -> blockPart1 with proper CFG
      BasicBlock* blockPart1 = SplitBlock(oldBlock, loadCondLoopExit->getNextNonDebugInstruction(), &DT, &LI);

      // Validate CFG after SplitBlock without inventing PHI incomings.
      finalizeSplitBlockConditionalRewrite(oldBlock, blockPart1, nullptr, "Phase 2: after SplitBlock");

      // Step 3: Create proper control flow structure
      // SplitBlock only splits the block but doesn't create the control flow we need
      // We need to manually create the conditional branch structure

      // Remove whatever terminator SplitBlock created
      oldBlock->getTerminator()->eraseFromParent();

      // Create the conditional branch: if (loadCondLoopExit) goto loopExit else goto blockPart1
      BranchInst::Create(loopExit, blockPart1, loadCondLoopExit, oldBlock);

      logger->debug("Created conditional branch: if (cond) goto loopExit else goto blockPart1");

      addConditionalExitIncomingForBoolPHIs(loopExit, oldBlock, true, "Phase 2: final");
      finalizeSplitBlockConditionalRewrite(oldBlock, blockPart1, loopExit, "Phase 2: final");
      verifyFunctionAfterRewrite(f, "Phase 2: final");

      // PHASE 3: Proper instruction movement instead of junkBlock hack
      // Move instructions to their proper destinations (coroutine blocks) or let DCE handle them
      for (Instruction * I : coroutineInstructions(coroutineBlocks))
      { 
        // Skip coroutine calls, branches, and PHI nodes as they have special handling
        if (isACoroCall(coroutineCalls, I) || dyn_cast<BranchInst>(I) || dyn_cast<PHINode>(I)) 
          continue;
        
        if (!(I->hasNUses(0))) {
          std::string instructionStr;
          llvm::raw_string_ostream rso(instructionStr);
          I->print(rso);
          logger->debug("Leaving coroutine instruction in place because it still has live uses: {}", rso.str());
          continue;
        }

        // Unused instructions can be left for DCE. There is no need to rewrite
        // live SSA values to null placeholders.
      }

      // Validate PHINodes after all transformations
      bool finalValidation = validateFunctionPHINodes(f, "after coroutine calls and cleanup with SplitBlock");
      verifyFunctionAfterRewrite(f, "after coroutine calls and cleanup with SplitBlock");
      
      // Phase 4: Optional detailed state dump when PHI validation fails.
      if (!finalValidation && dumpDetailedPhiFailures)
      {
        logger->error("PHINode validation failed - providing detailed state analysis for debugging");
        
        // Log the current state of all blocks that have PHINodes
        for (BasicBlock& BB : *f)
        {
          bool hasPhis = false;
          for (PHINode& phi : BB.phis())
          {
            hasPhis = true;
            break;
          }
          
          if (hasPhis)
          {
            logger->error("Block '{}' has PHINodes - analyzing state:", BB.getName().str());
            
            // Count predecessors
            int predCount = 0;
            for (pred_iterator PI = pred_begin(&BB), PE = pred_end(&BB); PI != PE; ++PI)
            {
              predCount++;
            }
            logger->error("  Predecessor count: {}", predCount);
            
            // Analyze each PHINode
            for (PHINode& phi : BB.phis())
            {
              std::string phiStr;
              llvm::raw_string_ostream rso(phiStr);
              phi.print(rso);
              logger->error("  PHINode: {}", phiStr);
              logger->error("    Incoming values: {} (expected: {})", phi.getNumIncomingValues(), predCount);
              
              // Log all incoming blocks and values
              for (unsigned i = 0; i < phi.getNumIncomingValues(); i++)
              {
                BasicBlock* incomingBlock = phi.getIncomingBlock(i);
                Value* incomingValue = phi.getIncomingValue(i);
                std::string valueStr;
                llvm::raw_string_ostream vso(valueStr);
                incomingValue->print(vso);
                logger->error("    Incoming[{}]: block='{}', value='{}'", i, incomingBlock->getName().str(), vso.str());
              }
            }
          }
        }
        
      }

    }

    bool dominatesONE(BasicBlock* BB, std::vector<BasicBlock*>& blocks, DominatorTree& DT)
    {//Returns true if BB domines one of the blocks in blocks
      for (BasicBlock* bb : blocks)
        if (DT.dominates(BB, bb))
          return true;
      return false;
    }

    bool isForeignFunctionLocalValue(Value *value, Function *function)
    {
      if (!value)
        return false;

      if (Instruction *instruction = dyn_cast<Instruction>(value))
        return instruction->getFunction() != function;
      if (Argument *argument = dyn_cast<Argument>(value))
        return argument->getParent() != function;
      if (BasicBlock *block = dyn_cast<BasicBlock>(value))
        return block->getParent() != function;

      return false;
    }

    Value *getSanitizedMetadataValue(Value *value, Function *function, ValueToValueMapTy *mapping)
    {
      if (!value)
        return nullptr;

      if (Instruction *instruction = dyn_cast<Instruction>(value))
      {
        if (!instruction->getParent())
          return nullptr;
      }
      else if (BasicBlock *block = dyn_cast<BasicBlock>(value))
      {
        if (!block->getParent())
          return nullptr;
      }

      if (isa<BasicBlock>(value) || value->getType()->isLabelTy())
        return nullptr;

      if (!isForeignFunctionLocalValue(value, function))
        return value;

      if (mapping && mapping->count(value))
      {
        if (Value *mappedValue = cast<Value>((*mapping)[value]))
        {
          if (!isForeignFunctionLocalValue(mappedValue, function) &&
              !isa<BasicBlock>(mappedValue) &&
              !mappedValue->getType()->isLabelTy())
            return mappedValue;
        }
      }

      return nullptr;
    }

    bool metadataAttachmentHasForeignLocalValue(
      Metadata *metadata,
      Function *function,
      SmallPtrSetImpl<Metadata*> &visited)
    {
      if (!metadata)
        return false;

      if (!visited.insert(metadata).second)
        return false;

      if (ValueAsMetadata *valueMetadata = dyn_cast<ValueAsMetadata>(metadata))
        return isForeignFunctionLocalValue(valueMetadata->getValue(), function);

      if (MDNode *node = dyn_cast<MDNode>(metadata))
      {
        for (const MDOperand &operand : node->operands())
        {
          if (metadataAttachmentHasForeignLocalValue(operand.get(), function, visited))
            return true;
        }
      }

      return false;
    }

    bool sanitizeDbgVariableIntrinsic(
      DbgVariableIntrinsic *debugIntrinsic,
      Function *function,
      ValueToValueMapTy *mapping,
      bool &changed)
    {
      changed = false;

      for (unsigned operandIndex = 0;
           operandIndex < debugIntrinsic->getNumVariableLocationOps();
           ++operandIndex)
      {
        Value *originalValue = debugIntrinsic->getVariableLocationOp(operandIndex);
        Value *sanitizedValue = getSanitizedMetadataValue(originalValue, function, mapping);

        if (sanitizedValue == originalValue)
          continue;

        if (!sanitizedValue)
          {
            logger->debug(
              "        Sanitizing debug intrinsic in {}: removing invalid location operand",
            function->getName().str());
          return false;
          }

        debugIntrinsic->replaceVariableLocationOp(operandIndex, sanitizedValue);
        changed = true;
      }

      return true;
    }

    void sanitizeFunctionMetadata(Function *function, ValueToValueMapTy *mapping = nullptr)
    {
      int sanitizedDebugIntrinsics = 0;
      int remappedDebugLocationOps = 0;
      int removedMetadataAttachments = 0;

      for (auto &BB : *function)
      {
        for (auto instructionIterator = BB.begin(); instructionIterator != BB.end(); )
        {
          Instruction *instruction = &*instructionIterator++;

          if (DbgVariableIntrinsic *debugIntrinsic = dyn_cast<DbgVariableIntrinsic>(instruction))
          {
            bool remappedLocation = false;
            if (!sanitizeDbgVariableIntrinsic(debugIntrinsic, function, mapping, remappedLocation))
            {
              instruction->eraseFromParent();
              sanitizedDebugIntrinsics++;
              continue;
            }

            if (remappedLocation)
              remappedDebugLocationOps++;
          }

          bool removeInstruction = false;
          unsigned operandCount = instruction->getNumOperands();
          for (unsigned operandIndex = 0; operandIndex < operandCount; ++operandIndex)
          {
            MetadataAsValue *metadataAsValue = dyn_cast<MetadataAsValue>(instruction->getOperand(operandIndex));
            if (!metadataAsValue)
              continue;

            ValueAsMetadata *valueMetadata = dyn_cast<ValueAsMetadata>(metadataAsValue->getMetadata());
            if (!valueMetadata)
              continue;

            Value *originalValue = valueMetadata->getValue();
            Value *sanitizedValue = getSanitizedMetadataValue(originalValue, function, mapping);
            if (sanitizedValue == originalValue)
              continue;

            if (!sanitizedValue)
            {
              removeInstruction = isa<DbgInfoIntrinsic>(instruction);
              if (removeInstruction)
              {
                logger->debug(
                  "        Sanitizing debug intrinsic in {}: removing invalid cross-function metadata operand",
                  function->getName().str());
              }
              break;
            }

            instruction->setOperand(
              operandIndex,
              MetadataAsValue::get(function->getContext(), ValueAsMetadata::get(sanitizedValue)));
          }

          if (removeInstruction)
          {
            instruction->eraseFromParent();
            sanitizedDebugIntrinsics++;
            continue;
          }

          SmallVector<std::pair<unsigned, MDNode *>, 4> metadataAttachments;
          instruction->getAllMetadata(metadataAttachments);
          for (const auto &attachment : metadataAttachments)
          {
            SmallPtrSet<Metadata*, 16> visited;
            if (!metadataAttachmentHasForeignLocalValue(attachment.second, function, visited))
              continue;

            instruction->setMetadata(attachment.first, nullptr);
            removedMetadataAttachments++;
            logger->debug(
              "        Sanitizing metadata attachment in {}: removing attachment kind {} from instruction",
              function->getName().str(),
              attachment.first);
          }
        }
      }

      if (sanitizedDebugIntrinsics > 0 || removedMetadataAttachments > 0)
      {
        logger->debug(
          "        Sanitized function metadata in {}: removed {} debug intrinsics, remapped {} debug location set(s), and removed {} metadata attachment(s)",
          function->getName().str(),
          sanitizedDebugIntrinsics,
          remappedDebugLocationOps,
          removedMetadataAttachments);
      }
    }

    bool runOnModule(Module &M) override 
    {
      logger->info("Starting compiler pass");
      bool modified = false;
      //maybe try finding the first load to a structure, prefetch those
      //must pay attention to structures on which you write address to a structure you prefetch
      //for example: MainList2->ListNode isn't interesting because we already loaded Symbol_377->next and this
      //is what we write in MainList2->ListNode

      //Ignore when source is outside the loop (we won't prefetch something that is not changing along the loop iteration)
      //Similarly, ignore when it's a global variable
      //Take care when the getelementptr is striding (like when you do ptr = ptr' + x) it shouldn't lead to checking the structure ptr'
      //but rather the structure ptr, whereas the usual getelementptr do not do such thing (src: b1.ll line 617 vs line 1356)

      //Idea to preftch: add a coroutine for each target load that replaces the given load, instead of loading you call the coroutine
      //Giving as parameter the next value of the variables it needs and which value depends on the loop iteration
      //the coroutine will prefetch the next element and store a pointer to it and return the previous value thx to the pointer stored.
      std::vector<Function *> calledFunctions = findCalledFunctions(M);
      //This is mandatory to avoid useless work because LLVM IR contains functions that are not called  
      
      std::vector<MDNode*> targetMDs;
      if (targetIdentification == "annotatedIR")
      {//We look for the annotations
        logger->debug("ROOT: Scanning LLVM IR for annotations");
        NamedMDNode * targets = M.getNamedMetadata("meta.targets");
        if (!targets)
        {
          logger->debug("No annotated targets found: module does not define meta.targets");
        }
        else for (int i = 0; i < targets->getNumOperands(); i++)
        {
          MDNode * mdNode = targets->getOperand(i);
          if (!contains(targetMDs, mdNode)) {
            std::string mdNodeStr;
            llvm::raw_string_ostream rso(mdNodeStr);
            mdNode->print(rso);
            logger->debug("  Adding MDNode {} to targets", rso.str());
            targetMDs.push_back(mdNode);
          }
        }
        logger->debug("Found {} annotated target(s)", targetMDs.size());
      }

      int funID = 0;
      Type *I32 = Type::getInt32Ty(M.getContext());
      logger->debug("ROOT: Processing set of called functions: <<");
      for(Function * f : calledFunctions) {
        if ((*f).size() == 0) continue;
        logger->debug("       - {} (id: {})", f->getName().str(), funID++);
      }
      funID = 0;
      for(Function * f : calledFunctions)
      {
        // main is only used as the root of the called-function traversal above.
        // It is intentionally excluded from transformations; the real heuristic
        // safety problem is parser or I/O helper code reached from main.
        if ((f->getName() == "main" || f->getName() == "test")) {
          logger->debug("  FUNCTION: Skipping {} (id: {})", f->getName().str(), funID);
          funID++;
          continue;
        }
        if ((*f).size() == 0) continue;
        if (targetIdentification == "heuristic" && containsArgumentParsing(f)) {
          logger->debug("  FUNCTION: Skipping {} (id: {}) from heuristic analysis because it contains argument parsing",
                        f->getName().str(), funID);
          funID++;
          continue;
        }
        logger->debug("");
        logger->debug("  FUNCTION: Processing loops in function {} (id: {})", f->getName().str(), funID);
        LoopInfo &LI = getAnalysis<LoopInfoWrapperPass>(*f).getLoopInfo();
        DominatorTree DT = DominatorTree(*f);

        int loopID = 0;
        for(Loop *L : LI)
        {
          BasicBlock* loopExit = L->getUniqueExitBlock();
          if (!loopExit) {
            //abort this loop if it has multiple exits
            logger->error("    \033[33mLOOP: Loop {} (id: {}) in function {} (id: {}) still has multiple exits\033[0m",
              L->getName().str(), loopID, f->getName().str(), funID);
            loopID++;
            continue;
          }

          // Check if loop should be excluded from optimization due to disruptive operations
          if (shouldExcludeLoopFromOptimization(L)) {
            std::string exclusionReason = "";
            if (containsArgumentParsing(L)) exclusionReason += "argument parsing, ";
            if (containsUserInputOperations(L)) exclusionReason += "user input operations, ";

            // Remove trailing comma and space
            if (!exclusionReason.empty()) {
              exclusionReason = exclusionReason.substr(0, exclusionReason.length() - 2);
            }

            logger->debug("    \033[33mLOOP: Excluding loop {} (id: {}) in function {} (id: {}) from optimization due to: {}\033[0m",
              L->getName().str(), loopID, f->getName().str(), funID, exclusionReason);
            loopID++;
            continue;
          }

          //TODO: order in which we consider the loops might have an impact
          //consider iterating on deep most first
          //Also, there might be issues with coroutines that have a loop inside them

          if (nbInstrInLoop(L) < 15) {
            logger->debug("    \033[31mLOOP: Skipping prefetching for loop {} (id: {}) in function {} (id: {}) as it has too few instructions\033[0m", L->getName().str(), loopID, f->getName().str(), funID);
            //mostly add overhead
            loopID++;
            continue;
          }

          //identify the target loads
          logger->debug("    LOOP: Processing loop {} (id: {}) in function {} (id: {})", L->getName().str(), loopID, f->getName().str(), funID);
          std::vector<Value*> defInLoop = getVarsDefinedInLoop(L);
          logger->debug("      Finding delinquent loads");
          std::vector<Instruction*> delinquentLoads = findDelinquentLoads(L, defInLoop, L->getSubLoopsVector(), targetMDs);
          if (delinquentLoads.empty()) {
            logger->debug("      \033[31mNo delinquent loads found for loop {} (id: {}) in function {} (id: {})\033[0m", L->getName().str(), loopID, f->getName().str(), funID);
          }       
          
          DominatorTree DT = DominatorTree(*f);

          auto compForSortedInsertion = [&DT](BasicBlock* b1, BasicBlock* b2){return b2 != b1 && DT.dominates(b2,b1);};
          //We use this lambda comparison function so that we create the coroutines in bottom up order
          //because the creation of the coroutine puts loads to the return variables in the exit block
          //and if that block is the entry of another coroutine then it will get destroyed
          //as the creation of a coroutine "removes" the block.
          std::map<BasicBlock*, std::vector<Instruction*>, decltype(compForSortedInsertion)> groupTargetsByDiamond(compForSortedInsertion);
          std::map<BasicBlock*, struct diamondInfo> diamMap;
          std::vector<Instruction*> otherTargets;
          if (!delinquentLoads.empty()) {
            logger->debug("      Categorizing identified delinquent loads for loop {} (id: {}) in function {} (id: {})", L->getName().str(), loopID, f->getName().str(), funID);
          }
          for (Instruction * target : delinquentLoads)
          {
            std::string instStr;
            llvm::raw_string_ostream rso(instStr);
            target->print(rso);
            logger->debug("        Processing load: {}", rso.str());
            struct diamondInfo diam = findTargetDiamond(target, DT, L->getLoopLatch(), L);
            if (diam.diamond.empty()) {
              logger->debug("          Diamond empty, adding load to otherTargets");
              otherTargets.push_back(target);
            } else if (groupTargetsByDiamond.contains(diam.entry)) {
              logger->debug("          Diamond exists, adding target to groupTargetsByDiamond[diam.entry]");
              groupTargetsByDiamond[diam.entry].push_back(target);
            } else {
              logger->debug("          No diamond exist, creating diamond with target and adding diamond to groupTargetsByDiamond");
              diamMap.insert({diam.entry, diam});
              groupTargetsByDiamond.insert({diam.entry, {target}});
            }
          }

          logger->debug("      Calling sortTargets on otherTargets");
          std::vector<Instruction*> coroutineLess;
          std::vector<Instruction*> withCoroutine;
          sortTargets(otherTargets, coroutineLess, withCoroutine, defInLoop, f, L); //finds targets in otherTargets that depend on a if and put the loads inside the if so that it becomes part of a diamond
          
          if (withCoroutine.empty()) {
            logger->debug("      No targets to turn into coroutines");
          } else {
            logger->debug("      Handling targets that can be made into coroutines");
          }
          for (Instruction * target : withCoroutine)
          {
            std::string instStr;
            llvm::raw_string_ostream rso(instStr);
            target->print(rso);
            logger->debug("          Handling target: {}", rso.str());
            struct diamondInfo diam = findTargetDiamond(target, DT, L->getLoopLatch(), L);
            if (diam.diamond.empty())
            {
              dbgs() << "Error (aborting): diamond empty for a load depending on a if: " << *target << " in" << f->getName() << "\n";
              return modified;
            }
            if (groupTargetsByDiamond.contains(diam.entry))
              groupTargetsByDiamond[diam.entry].push_back(target);
            else
            {
              diamMap.insert({diam.entry, diam});
              groupTargetsByDiamond.insert({diam.entry, {target}});
            }
          }

          if (coroutineLess.empty()) {
            logger->debug("      No targets are always executed");
          } else {
            logger->debug("      Handling targets that are always executed");
          }
          //handle the targets that are always executed
          if (prefetchOtherTargets(coroutineLess, diamMap, defInLoop, f, L))
            modified = true;

          int coroID = 0;
          std::vector<CallInst*> coroutineCalls;
          
          if (groupTargetsByDiamond.empty()) {
            logger->debug("      No targets in groupTargetsByDiamond");
          } else {
            logger->debug("      Handling targets in groupTargetsByDiamond");
          }
          for (std::pair<BasicBlock*,std::vector<Instruction*>> p : groupTargetsByDiamond)
          {
            logger->debug("        Processing groupTargetsByDiamond entry for BasicBlock {}", p.first->getName().str());
            DominatorTree DT = DominatorTree(*f); //we recompute it because it might change with the otherTargets
            struct diamondInfo diamInf = diamMap[p.first];
            std::vector<BasicBlock *> coroutineBlocks = diamInf.diamond;
            BasicBlock * diamExit = diamInf.exit;
            BasicBlock * diamEntry = diamInf.entry;

            logger->debug("        Coroutine target instructions");
            for (Instruction *target : p.second) {
              std::string instStr;
              llvm::raw_string_ostream rso(instStr);
              target->print(rso);
              logger->debug("        :  {}", rso.str());
            }

            if (diamEntry == L->getHeader()) {
              logger->debug("        \033[31mThe diamond is the whole loop, no point in turning to coroutine\033[0m");
              continue; //it's pointless to remove the whole loop and put it in a coroutine
            }

            //First, we compute the arguments to pass to the coroutine
            //(values used in the coroutineBlocks but not defined in it)
            std::vector<Value *> coroArgs;
            for (BasicBlock * BB : coroutineBlocks)
              for (Instruction & I : *BB)
                for (Value * op : I.operands())
                  if (!contains(coroutineBlocks, op) && !contains(coroArgs, op) && ((dyn_cast<Instruction>(op)) || (dyn_cast<Argument>(op))))
                    coroArgs.push_back(op);
            for (PHINode & pn : diamExit->phis())
            {
              for (Value * op : pn.incoming_values())
              {//We also add the values taken by the exit phis because they are to be stored in a return variable from inside the coroutine
                if (!contains(coroArgs, op) && !contains(coroutineBlocks, op) && !(dyn_cast<GlobalVariable>(op) || dyn_cast<Constant>(op)))
                  coroArgs.push_back(op);
              }
            }
            Instruction * lastArg = getLastArg(coroArgs, L);

            logger->debug("        Checking viability of coroutine creation");
            //check if the coroutine can actually be done without altering the execution or if it risks not being timely
            std::vector<Instruction*> prefetchableTargets;
            //TODO: find a way to solve the resume issue, the first prefetch leads to a hold
            //then the resume resumes from this load and if a prefetch happens after, it makes
            //the application bug because will not be resumed in time (only one call in the main loop resumes the coro)
            //Sol1: take only one prefetch per coro (but which one)
            //Sol2: a bit more accurate, take one prefetch per group of dependent prefetches (if two prefetches are in distinct
            //branches of the diamond, they can both be kept)
            //There might be an even better solution
            //Done Sol2 but taking the first prefetch only, maybe I can take the first of those that have a value/control dep
            //and delay the prefetches until reaching the last one, but it might make them less timely
            std::vector<Instruction*> potentialTargets = p.second;
            sort(potentialTargets, [L, this](Instruction* i1, Instruction* i2){return i1 != i2 && !isBefore(i2, i1, L);});
            //We sort to compute first the elements that are independent and then take the first in the dependence
            for (Instruction * potentialTarget : potentialTargets)
            {
              std::string instStr;
              llvm::raw_string_ostream rso(instStr);
              potentialTarget->print(rso);
              if (cannotCreateCoroutine(L, DT, coroutineBlocks, diamEntry, coroArgs, lastArg, potentialTarget)) {
                logger->debug("        \033[31mCoroutine creation not viable for target {}\033[0m", rso.str());
                continue;
              }
              bool skip = false;
              for (Instruction * t : prefetchableTargets)
              {
                if (isBefore(t, potentialTarget, L))
                {
                  //we ignore dependent targets, taking only the first one because prefetching it will prevent
                  //prefetching the others
                  skip = true;
                  break;
                }
              }
              if (skip) continue;
              prefetchableTargets.push_back(potentialTarget);
            }

            int nbTargets = prefetchableTargets.size();

            if (nbTargets == 0) continue;
 
            // Start coroutine creation
            modified = true;
            std::string coroString = "coro"+std::to_string(funID)+"-"+std::to_string(loopID)+"-"+std::to_string(coroID);
            logger->debug("        Starting creation of coroutine {}", coroString);

            std::vector<Type*> argTypes;
            for (Value * v : coroArgs)
              argTypes.push_back(v->getType());

            FunctionType * FT = FunctionType::get(Type::getVoidTy(M.getContext()), argTypes, false);
            Function * coro = Function::Create(FT, Function::InternalLinkage, coroString, &M);

            struct GVarInfo globVars = getGlobalReturnVariables(M, f, coroutineBlocks, diamExit, coroString);
            std::vector<GlobalVariable*> returnVars = globVars.returnVars;
            std::map<GlobalVariable *, Instruction*> GVarMap = globVars.GVarMap;

            bool hasConditionalExitGlobal = false;
            for (BasicBlock* BB : coroutineBlocks)
            {
              Instruction* terminator = BB->getTerminator();
              if (BranchInst* Br = dyn_cast<BranchInst>(terminator))
              {
                bool canJumpToExit = false;
                for (int ind = 0; ind < Br->getNumSuccessors(); ind++)
                {
                  if (Br->getSuccessor(ind) == loopExit)
                  {
                    canJumpToExit = true;
                    break;
                  }
                }
                if (canJumpToExit)
                {
                  hasConditionalExitGlobal = true;
                  break;
                }
              }
            }

            //We create the coroutine's BBs
            //The entry
            BasicBlock *BBentry = BasicBlock::Create(coro->getContext(), "entry", coro);

            //We copy the diamond's blocks
            std::vector<BasicBlock*> newBlocks;
            ValueToValueMapTy VMap;
            for (BasicBlock * BB : coroutineBlocks)
            {
              BasicBlock * newBB = CloneBasicBlock(BB, VMap, "_clone", coro, NULL, NULL);
              newBlocks.push_back(newBB);
              VMap[BB] = newBB;
            }

            //Create the exit
            BasicBlock *BBexit = BasicBlock::Create(coro->getContext(), "exit", coro);
            IRBuilder<> BuilderExit(BBexit);
            BuilderExit.CreateRetVoid();

            M.getOrInsertGlobal(coroString+".return-conditional-exit", BuilderExit.getInt1Ty());
            GlobalVariable* conditionalExitReturnGVar = M.getNamedGlobal(coroString+".return-conditional-exit");
            conditionalExitReturnGVar->setLinkage(GlobalValue::InternalLinkage);
            conditionalExitReturnGVar->setAlignment(Align(4));
            conditionalExitReturnGVar->setInitializer(BuilderExit.getInt1(0));
            conditionalExitReturnGVar->setConstant(false);
              
            //We create the coroutine's state
            M.getOrInsertGlobal(coroString+".state", BuilderExit.getInt8Ty());
            GlobalVariable* gVar = M.getNamedGlobal(coroString+".state");
            gVar->setLinkage(GlobalValue::InternalLinkage);
            gVar->setAlignment(Align(4));
            gVar->setInitializer(BuilderExit.getInt8(0));
            gVar->setConstant(false);
            IRBuilder<> BuilderEntry(BBentry);
            LoadInst * loadGVar = BuilderEntry.CreateAlignedLoad(BuilderExit.getInt8Ty(), gVar, Align(4), false, "");
            BasicBlock * preExit = BasicBlock::Create(coro->getContext(), "preExit", coro, BBexit);
            SwitchInst * entrySwitch = BuilderEntry.CreateSwitch(loadGVar, preExit, nbTargets+1);
            IRBuilder<> BuilderPreExit(preExit);
            BuilderPreExit.CreateBr(BBexit);
            StoreInst * stateSet0 = new StoreInst(ConstantInt::get(Type::getInt8Ty(coro->getContext()),0), gVar, preExit->getTerminator());
            entrySwitch->addCase(ConstantInt::get(Type::getInt8Ty(coro->getContext()),0), cast<BasicBlock>(VMap[diamEntry]));

            VMap[diamExit] = BBexit;
            VMap[BBexit] = diamExit;
            int i = 0;
            for (Value * arg : coroArgs)
            {
              VMap[arg] = coro->getArg(i);
              VMap[coro->getArg(i)] = arg;
              if (arg->isUsedByMetadata())
              {
                SmallVector<DbgVariableIntrinsic *> DbgUsers;
                findDbgUsers(DbgUsers, arg);
                for (auto *DVI : DbgUsers) 
                {
                  if (contains(newBlocks, DVI->getParent()))
                    DVI->replaceVariableLocationOp(arg, coro->getArg(i));
                }
              }
              i++;
            }
            //We replace the values to the new ones
            replaceAllUses(newBlocks, VMap);
            sanitizeFunctionMetadata(coro, &VMap);
            
            std::vector<BasicBlock*> prefetchBlocks;

            for (int i = 0; i < nbTargets; i++)
            {
              Instruction * target = prefetchableTargets[i];
              // debuglog the instruction
              std::string instStr;
              llvm::raw_string_ostream rso(instStr);
              target->print(rso);
              logger->debug("        \033[32mInserting prefetch in coroutine for target instruction: {}\033[0m", rso.str());
              coroutinePrefetchInsertions++;

              //We create the prefetch and split the block for the hold/resume
              Function * PrefetchFunc = Intrinsic::getDeclaration(&M, Intrinsic::prefetch, target->getOperand(0)->getType());
              Instruction * targetAddr = cast<Instruction>(VMap[target->getOperand(0)]);
              CallInst * prefetch = CallInst::Create(PrefetchFunc, {targetAddr, ConstantInt::get(I32, 0), ConstantInt::get(I32, 0), ConstantInt::get(I32, 1)});
              prefetch->insertBefore(cast<Instruction>(VMap[target]));
              BasicBlock * resumingBlc = prefetch->getParent()->splitBasicBlock(cast<Instruction>(VMap[target]));
              auto iterator = newBlocks.begin();
              while (*iterator != prefetch->getParent())
                iterator++;
              iterator++;
              newBlocks.insert(iterator, resumingBlc);
              
              // Validate PHINodes after splitting coroutine blocks
              validatePHINodes(prefetch->getParent(), "after coroutine block split");
              validatePHINodes(resumingBlc, "after coroutine block split");
              sanitizeFunctionMetadata(coro, &VMap);
              if (!hasExternalSuccessorReferences(coro))
                verifyFunctionAfterRewrite(coro, "after coroutine block split");
              else
                logger->debug(
                  "Skipping verifyFunction for function '{}' (context: after coroutine block split) until conditional-exit rewrites remove external successors",
                  coro->getName().str());
              StoreInst * stateSet0 = new StoreInst(ConstantInt::get(Type::getInt8Ty(coro->getContext()),0), gVar, resumingBlc->getFirstNonPHI());
              prefetch->getParent()->getTerminator()->setOperand(0, BBexit);
              prefetchBlocks.push_back(prefetch->getParent());
              
              StoreInst * stateSet1 = new StoreInst(ConstantInt::get(Type::getInt8Ty(coro->getContext()),i+1), gVar, prefetch->getParent()->getTerminator());
              entrySwitch->addCase(ConstantInt::get(Type::getInt8Ty(coro->getContext()),i+1), resumingBlc);
              transferPHIIncomingForNewPredecessor(
                resumingBlc,
                prefetch->getParent(),
                BBentry,
                "after coroutine resume edge rewrite");
              pruneInvalidIncomingForPHIs(prefetch->getParent(), "after coroutine resume edge rewrite");
              pruneInvalidIncomingForPHIs(resumingBlc, "after coroutine resume edge rewrite");
              validatePHINodes(prefetch->getParent(), "after coroutine resume edge rewrite");
              validatePHINodes(resumingBlc, "after coroutine resume edge rewrite");
              sanitizeFunctionMetadata(coro, &VMap);

              // Now we need to split the coroutine's code in 2
              //- One that will compute whether the load is done
              //- Another that will do the rest of the computations
              std::map<BasicBlock *, std::vector<Instruction*>> controlInstructions = backwardSearch(newBlocks,  cast<Instruction>(prefetch)->getParent(), cast<Instruction>(VMap[target->getOperand(0)]));
              std::map<BasicBlock *, std::vector<Instruction*>> otherInstructions = difference(newBlocks, controlInstructions);

              DominatorTree coroDT(*coro);
              moveOtherInstInResume(otherInstructions, resumingBlc, stateSet0, stateSet1, prefetch, coroDT);
              
              std::vector<Instruction*> commonInstructions = findCommonPart(controlInstructions, resumingBlc);
              
              moveCommonInstInEntry(newBlocks, commonInstructions, BBentry);

              //We can only move writes that are in the diamEntry, the others might not be executed
              //depending on the conditionals, thus we cannot consider target loads for which the diamond
              //contains writes that may influence the previous code and are not in the diamEntry
              moveWritingInstInResume(diamEntry, resumingBlc, VMap, L);

              sanitizeFunctionMetadata(coro, &VMap);
              if (!hasExternalSuccessorReferences(coro))
                verifyFunctionAfterRewrite(coro, "after coroutine resume partitioning");
              else
                logger->debug(
                  "Skipping verifyFunction for function '{}' (context: after coroutine resume partitioning) until conditional-exit rewrites remove external successors",
                  coro->getName().str());
            }
            //We add the stores to the return variables
            addReturnStores(returnVars, GVarMap, coroutineBlocks, VMap, BBentry, BBexit);

          
            
            //Finally, we now add the calls to the coroutine
            //and remove the original diamond

            //for now it's done in a very unsatifactory manner
            //TODO: make it clean
            //here we move all instructions to a newly created "junk" block
            //which is unreachable so that further optimizations will remove it
            //because when I remove something (instr or BB) the pass crashes
            
            BasicBlock* conditionalExitBlock = NULL;
            for (BasicBlock& BB : *coro)
            {
              if (BranchInst* Br = dyn_cast<BranchInst>(BB.getTerminator()))
              {
                for (int i = 0; i < Br->getNumSuccessors(); i++)
                {
                  if (Br->getSuccessor(i) == loopExit)
                  {
                    if (!conditionalExitBlock)
                    {
                      conditionalExitBlock = BasicBlock::Create(coro->getContext(), "", coro, BBexit);
                      BranchInst* brToExit = BranchInst::Create(BBexit, conditionalExitBlock);
                      new StoreInst(ConstantInt::get(Type::getInt1Ty(coro->getContext()),1), conditionalExitReturnGVar, brToExit);                      
                    }
                    Br->setSuccessor(i, conditionalExitBlock);
                  }
                }
              }
            }

            BasicBlock* newLoopExit = loopExit;
            if (conditionalExitBlock)
            {
              int retCount = 0;
              wireConditionalExitPHIs(M, f, loopExit, conditionalExitBlock, newLoopExit, VMap, coroString, retCount);
            }
            
            // Validate the fully created coroutine before adding it back to the source code.
            sanitizeFunctionMetadata(coro, &VMap);
            validateFunctionPHINodes(coro, "coroutine " + coroString + " before adding to source code");
            verifyFunctionAfterRewrite(coro, "coroutine " + coroString + " before adding to source code");

            logger->debug("        Adding coroutine call to source code");
            addCoroCallsAndCleanSourceCode(L, f, coro, diamEntry, coroutineCalls, coroutineBlocks, coroArgs, lastArg, conditionalExitReturnGVar, newLoopExit, LI, DT);
            logger->debug("        Coroutine call added");
            
            // Validate PHINodes after adding coroutine calls to source code
            validateFunctionPHINodes(f, "after adding coroutine calls for " + coroString);

            //We add a block to put the instant exit state in case no prefetch is reached
            BasicBlock * BBset2 = BasicBlock::Create(coro->getContext(), "", coro, BBexit);
            BranchInst* brToExit = BranchInst::Create(BBexit, BBset2);
            StoreInst * stateSet2 = new StoreInst(ConstantInt::get(Type::getInt8Ty(coro->getContext()),2), gVar, brToExit);

            //One last thing for the coroutine code:
            //At that point, when a block exits the coroutine with state 0
            //before prefetching (because a conditional is leading somewhere else)
            //then the state isn't updated, we have to replace those branches to BBexit
            //by branches to stateSet2
            //These blocks are all dominated by the VMap[diamEntry] block so we find them that way

            DominatorTree coroDT(*coro);
            for (BasicBlock & BB : *coro)
            {
              //we skip blocks that are not dominated by the entry (they are blocks for when the coroutine is resumed)
              //we skip the prefetch block because it should set state to 1 to inform that it has prefetched
              //we skip the BBset2 block because it has to go to the exit otherwise we loop infinitely
              if (contains(prefetchBlocks, &BB) || &BB == BBset2 || &BB == preExit) continue;
              BasicBlock * blockToJumpOn = NULL;
              if (dominatesONE(&BB, prefetchBlocks, coroDT))
                blockToJumpOn = BBset2;
              else
              continue;
              int opN = 0;
              for (Value * op : BB.getTerminator()->operands())
              {
                if (op == BBexit)
                  BB.getTerminator()->setOperand(opN, blockToJumpOn);
                opN++;
              }
            }            
            coroID++;
          }
          loopID++;
        }
        funID++;
      }
      
      // Final metadata sanitization pass after all rewrites.
      for (Function& F : M)
      {
        if (!F.isDeclaration())
        {
          sanitizeFunctionMetadata(&F);
        }
      }

      // Final PHINode validation for all functions before module verification
      for (Function& F : M)
      {
        if (!F.isDeclaration())
        {
                  validateFunctionPHINodes(&F, "final validation");
        }
      }
      
      if (verifyModule(M, &errs())) {
        logger->error("Module verification failed after transformations!");
        //M.print(errs(), nullptr); // Print the module to the error stream for debugging
        return false;
      } else {
        logger->info("Module verification succeeded");
      }
      logger->info("Direct prefetch instructions added: {}", directPrefetchInsertions);
      logger->info("Coroutine prefetch instructions added: {}", coroutinePrefetchInsertions);
      logger->info("Compiler pass completed");
      return modified;    }

    bool isArgumentParsingFunctionName(StringRef funcName) {
        return funcName.contains("getopt") ||
               funcName.contains("atoi") ||
               funcName.contains("atol") ||
               funcName.contains("strtol") ||
               funcName.contains("strtoul") ||
               funcName.contains("sscanf") ||
               funcName.contains("parse");
    }

    bool isUserInputFunctionName(StringRef funcName) {
        return funcName.contains("scanf") ||
               funcName.contains("fscanf") ||
               funcName.contains("gets") ||
               funcName.contains("fgets") ||
               funcName.contains("getchar") ||
               funcName.contains("fgetc") ||
               funcName.contains("getline") ||
               funcName.contains("getdelim");
    }

    // Helper function to check if a function is a dedicated argument-parsing helper.
    bool containsArgumentParsing(const Function* F) {
        for (const BasicBlock& BB : *F) {
            for (const Instruction& I : BB) {
                if (const CallInst* CI = dyn_cast<CallInst>(&I)) {
                    if (const Function* Callee = CI->getCalledFunction()) {
                        if (isArgumentParsingFunctionName(Callee->getName())) {
                            return true;
                        }
                    }
                }
            }
        }
        return false;
    }

    // Helper function to check if a loop contains argument parsing operations
    bool containsArgumentParsing(const Loop* L) {
        for (BasicBlock* BB : L->getBlocks()) {
            for (Instruction& I : *BB) {
                if (CallInst* CI = dyn_cast<CallInst>(&I)) {
                    if (Function* F = CI->getCalledFunction()) {
                        if (isArgumentParsingFunctionName(F->getName())) {
                            return true;
                        }
                    }
                }
            }
        }
        return false;
    }

    // Helper function to check if a loop contains user input operations that require waiting for user interaction
    bool containsUserInputOperations(const Loop* L) {
        for (BasicBlock* BB : L->getBlocks()) {
            for (Instruction& I : *BB) {
                if (CallBase* CB = dyn_cast<CallBase>(&I)) {
                    if (Function* F = CB->getCalledFunction()) {
                        // Check for direct user input functions that require waiting for user interaction
                        if (isUserInputFunctionName(F->getName())) {
                            return true;
                        }

                        // Potentially aggressive exclusions (commented out for now):
                        // Output operations that might be used for user feedback:
                        // funcName.contains("printf") || funcName.contains("fprintf") ||
                        // funcName.contains("puts") || funcName.contains("fputs") ||
                        // File I/O operations:
                        // funcName.contains("fopen") || funcName.contains("fclose") ||
                        // funcName.contains("read") || funcName.contains("write") ||
                        // Memory management:
                        // funcName.contains("malloc") || funcName.contains("free") ||
                        // funcName.contains("calloc") || funcName.contains("realloc")
                    }
                }
            }
        }
        return false;
    }

    // Main function to check if a loop should be excluded from optimization
    bool shouldExcludeLoopFromOptimization(const Loop* L) {
        // Only exclude loops that contain:
        // 1. Argument parsing operations
        if (containsArgumentParsing(L)) return true;

        // 2. User input operations that require waiting for user interaction
        if (containsUserInputOperations(L)) return true;

        return false;
    }
  };
}

char dynamicStructurePrefetchingPass::ID = 0;
static RegisterPass<dynamicStructurePrefetchingPass> X("dynamicStructurePrefetchingPass", "Dynamic structure prefetching pass");
